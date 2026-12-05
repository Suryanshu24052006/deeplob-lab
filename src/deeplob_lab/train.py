"""Train DeepLOB or the Transformer on FI-2010 and write test metrics + backtest to results/.

Example:
  python -m deeplob_lab.train --data-dir data --model deeplob --horizon 10
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .backtest import backtest, equity_curve
from .data import LOBWindows, class_weights, load_split
from .features import mid_price
from .metrics import report
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str, loss_fn=None):
    model.eval()
    preds, losses = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        if loss_fn is not None:
            losses.append(loss_fn(logits, yb).item() * len(yb))
        preds.append(logits.argmax(1).cpu())
    pred = torch.cat(preds).numpy()
    loss = sum(losses) / len(pred) if losses else float("nan")
    return pred, loss


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--model", choices=["deeplob", "transformer"], default="deeplob")
    p.add_argument("--horizon", type=int, default=10, choices=[10, 20, 30, 50, 100])
    p.add_argument("--T", type=int, default=100, help="events per input window")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10, help="early-stopping patience on val loss")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--adam-eps", type=float, default=1e-8, help="the paper used eps=1 with lr=0.01")
    p.add_argument("--class-weights", action="store_true", help="weight the loss by inverse class frequency")
    p.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping (0 = off)")
    p.add_argument("--amp", action="store_true", help="mixed precision on CUDA (faster on Colab/Kaggle GPUs)")
    p.add_argument("--max-cols", type=int, default=None, help="use only the first N events of each file (quick runs)")
    p.add_argument("--labels", choices=["fi2010", "future"], default="fi2010",
                   help="future = labels recomputed from prices strictly after each event (no overlap with the input)")
    p.add_argument("--normalize", choices=["none", "zscore"], default="zscore",
                   help="zscore = per-feature mean/std fitted on the training block only (prices ~0.26 and "
                        "volumes ~0.003 in the DecPre files are otherwise on very different scales)")
    p.add_argument("--train-stride", type=int, default=1, help="use every n-th training window (CPU runs)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)

    set_seed(a.seed)
    run = f"{a.model}_k{a.horizon}_seed{a.seed}" + ("_future" if a.labels == "future" else "")
    out = Path(a.out) / run
    out.mkdir(parents=True, exist_ok=True)

    (xtr, ytr), (xva, yva), (xte, yte) = load_split(a.data_dir, a.horizon, max_cols=a.max_cols,
                                                    labels=a.labels)
    alpha = load_split.alpha
    if a.normalize == "zscore":
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
        xtr_n, xva_n, xte_n = ((v - mu) / sd for v in (xtr, xva, xte))
    else:
        xtr_n, xva_n, xte_n = xtr, xva, xte
    ds_tr = LOBWindows(xtr_n.astype(np.float32), ytr, a.T, stride=a.train_stride)
    ds_va = LOBWindows(xva_n.astype(np.float32), yva, a.T)
    ds_te = LOBWindows(xte_n.astype(np.float32), yte, a.T)
    kw = dict(batch_size=a.batch_size, num_workers=a.num_workers, pin_memory=a.device.startswith("cuda"))
    dl_tr = DataLoader(ds_tr, shuffle=True, drop_last=True, **kw)
    kw_eval = {**kw, "batch_size": 4 * a.batch_size}  # no gradients, so bigger batches are fine
    dl_va, dl_te = DataLoader(ds_va, **kw_eval), DataLoader(ds_te, **kw_eval)
    print(f"windows  train {len(ds_tr):,}  val {len(ds_va):,}  test {len(ds_te):,}")

    model = build_model(a.model, a.T).to(a.device)
    n_params = sum(t.numel() for t in model.parameters())
    weights = class_weights(ytr[ytr >= 0]).to(a.device) if a.class_weights else None
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=a.adam_eps)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=max(1, a.patience // 3))
    use_amp = a.amp and a.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if a.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    best, best_epoch, history = float("inf"), -1, []
    for epoch in range(a.epochs):
        model.train()
        t0, run_loss, seen = time.time(), 0.0, 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(a.device), yb.to(a.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            if a.clip > 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(yb)
            seen += len(yb)
        va_pred, va_loss = predict(model, dl_va, a.device, loss_fn)
        va_f1 = report(ds_va.labels(), va_pred)["f1_macro"]
        sched.step(va_loss)
        lr_now = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": run_loss / max(seen, 1), "val_loss": va_loss,
                        "val_f1": va_f1, "lr": lr_now})
        print(f"epoch {epoch:3d}  train {run_loss / max(seen, 1):.4f}  val {va_loss:.4f}  "
              f"val F1 {va_f1:5.2f}  lr {lr_now:.1e}  {time.time() - t0:.0f}s")
        if va_loss < best:
            best, best_epoch = va_loss, epoch
            torch.save(model.state_dict(), out / "best.pt")
        elif epoch - best_epoch >= a.patience:
            print(f"early stop: no val improvement for {a.patience} epochs")
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=a.device))
    te_pred, _ = predict(model, dl_te, a.device)
    test = report(ds_te.labels(), te_pred)
    mids = mid_price(xte)[a.T - 1:][ds_te.idx]
    trading = [backtest(mids, te_pred, c, hold=h) for h in (1, a.horizon) for c in (0.0, 0.5, 1.0, 2.0)]

    result = {"run": run, "config": vars(a), "params": n_params, "best_epoch": best_epoch, "label_alpha": alpha,
              "history": history, "test": test, "backtest": trading,
              "curve": equity_curve(mids, te_pred, hold=a.horizon)}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"\nTEST  acc {test['accuracy']}  P {test['precision_macro']}  R {test['recall_macro']}  "
          f"F1 {test['f1_macro']}   (written to {out / 'metrics.json'})")
    return result


if __name__ == "__main__":
    main()
