"""Build README figures (assets/*.png) and the dashboard data (docs/data.js) from results/.

  python scripts/build_site.py --results results --data-dir data

The data directory is optional; with it, the label-balance and mid-price figures are added.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deeplob_lab.data import HORIZON_ROW, TEST_FILES, load_matrix  # noqa: E402

PAPER_F1 = {10: 83.40, 20: 72.82, 50: 80.35}  # DeepLOB, FI-2010 Setup 2 (arXiv:1808.03668)
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def collect(results: Path) -> list[dict]:
    runs = []
    for f in sorted(results.glob("*/metrics.json")):
        r = json.loads(f.read_text())
        cfg = r["config"]
        if "run" in r:
            runs.append({"model": cfg["model"], "features": "raw order book", "k": cfg["horizon"],
                         "labels": cfg.get("labels", "fi2010"), "seed": cfg.get("seed", 0),
                         "f1": r["test"]["f1_macro"], "acc": r["test"]["accuracy"],
                         "curve": r.get("curve"), "deep": True,
                         "train_stride": cfg.get("train_stride", 1), "epochs_run": len(r.get("history", []))})
            continue
        for name in ("logreg", "gbm"):
            if name in r:
                runs.append({"model": name, "features": cfg.get("feature_set", "all"), "k": cfg["horizon"],
                             "labels": cfg.get("labels", "fi2010"),
                             "f1": r[name]["test"]["f1_macro"], "acc": r[name]["test"]["accuracy"],
                             "curve": r[name].get("curve"), "deep": False,
                             "max_cols": cfg.get("max_cols")})
    return runs


def label_stats(data_dir: Path) -> tuple[dict, dict]:
    mats = [load_matrix(data_dir / f) for f in TEST_FILES]
    test = np.hstack(mats)
    shares = {}
    for k, row in HORIZON_ROW.items():
        lab = test[-5 + row]
        shares[k] = {name: round(100 * float(np.mean(lab == v)), 1)
                     for name, v in (("up", 1), ("stationary", 2), ("down", 3))}
    m = mats[-1]
    n = 1500
    mid = (m[0, :n] + m[2, :n]) / 2
    sample = {"mid": np.round(mid, 5).tolist(), "label_k10": (m[-5, :n].astype(int) - 1).tolist()}
    return shares, sample


def label_lag(data_dir: Path, shifts=range(-60, 21)) -> dict:
    """Correlation between the shipped label (+1 up, -1 down, 0 otherwise) and the smoothed
    future return anchored `s` events away from the labelled event, on one test file."""
    m = load_matrix(data_dir / TEST_FILES[1]).astype(np.float64)
    mid = (m[0] + m[2]) / 2
    n = len(mid)
    cs = np.concatenate([[0.0], np.cumsum(mid)])
    jumps = np.flatnonzero(np.abs(np.diff(mid)) / mid[:-1] > 0.05)
    t = np.arange(200, n - 200)
    keep = np.ones(len(t), bool)
    for b in jumps:
        keep &= ~((t - 150 <= b) & (t + 150 >= b))
    t = t[keep]
    out = {"shifts": list(shifts)}
    for k, row in ((10, 0), (50, 3), (100, 4)):
        lab = m[-5 + row, t]
        y = (lab == 1).astype(float) - (lab == 3)
        cors = []
        for sft in shifts:
            tt = t + sft
            r = ((cs[tt + k + 1] - cs[tt + 1]) / k - mid[tt]) / mid[tt]
            cors.append(round(float(np.corrcoef(r, y)[0, 1]), 4))
        out[str(k)] = cors
    return out


def fig_label_test(runs: list[dict], out: Path) -> None:
    ks = sorted({r["k"] for r in runs if r["labels"] == "future"})
    if not ks:
        return
    groups = [("gbm", "all", "Boosting,\nall features"), ("gbm", "returns", "Boosting,\npast returns"),
              ("gbm", "book", "Boosting,\norder book"), ("logreg", "all", "Logistic,\nall features"),
              ("deeplob", "raw order book", "DeepLOB\n(this repo)")]

    def f1(model, feat, k, lab):
        v = [r["f1"] for r in runs if r["model"] == model and r["features"] == feat and r["k"] == k and r["labels"] == lab]
        return float(np.mean(v)) if v else np.nan

    fig, axes = plt.subplots(1, len(ks), figsize=(5.4 * len(ks), 3.7), squeeze=False, sharey=True)
    w = 0.38
    for ax, k in zip(axes[0], ks):
        g = [x for x in groups if not np.isnan(f1(x[0], x[1], k, "fi2010"))]
        xs = np.arange(len(g))
        for i, (lab, color, name) in enumerate((("fi2010", "#2b6cb0", "FI-2010 labels (as shipped)"),
                                                ("future", "#c05621", "Future-only labels"))):
            bars = ax.bar(xs + (i - 0.5) * w, [f1(m, f, k, lab) for m, f, _ in g], w, color=color, label=name)
            ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
        ax.axhline(100 / 3, color="black", linewidth=0.8, linestyle=":")
        ax.set_xticks(xs, [x[2] for x in g], fontsize=8)
        ax.set_title(f"k = {k}", loc="left", fontsize=10)
        ax.set_ylim(0, 100)
    axes[0][0].set_ylabel("Macro F1 (%)")
    axes[0][0].text(-0.45, 100 / 3 + 1.5, "chance", fontsize=8, ha="left")
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Re-anchor the labels in the future and most of the skill disappears", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "label_test.png")
    plt.close(fig)


def fig_lag(lag: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.3))
    for k, color in (("10", "#2b6cb0"), ("50", "#c05621"), ("100", "#718096")):
        ax.plot(lag["shifts"], lag[k], color=color, label=f"k = {k}")
        i = int(np.argmax(lag[k]))
        ax.plot(lag["shifts"][i], lag[k][i], "o", color=color, markersize=4)
    ax.axvline(0, color="black", linewidth=0.8, linestyle=":")
    ax.text(0.5, ax.get_ylim()[1] * 0.95, "the labelled event", fontsize=8, va="top")
    ax.set_xlabel("anchor of the future-return window, relative to the labelled event (events)")
    ax.set_ylabel("correlation with label")
    ax.set_title("FI-2010 labels match a price move that starts a few events BEFORE the label", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "label_lag.png")
    plt.close(fig)


def fig_equity(runs: list[dict], out: Path) -> None:
    """Boosting (all features) trained on shipped vs future-only labels, before and after 1 bp costs."""
    sel = [r for r in runs if r["model"] == "gbm" and r["features"] == "all" and r["curve"]]
    ks = sorted({r["k"] for r in sel if r["labels"] == "future"})
    if not ks:
        return
    fig, axes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 3.4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        for lab, color, name in (("fi2010", "#2b6cb0", "shipped labels"), ("future", "#c05621", "future-only labels")):
            r = next((r for r in sel if r["k"] == k and r["labels"] == lab), None)
            if r is None:
                continue
            c = r["curve"]
            g, t = np.array(c["gross_cum"]), np.array(c["turnover_cum"])
            ax.plot(c["x"], g, "-", color=color, label=f"{name} (F1 {r['f1']:.0f}), no cost")
            ax.plot(c["x"], g - t * 1.0 / 1e4, ":", color=color, label=f"{name}, 1 bp per trade")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(f"k = {k}", loc="left", fontsize=10)
        ax.set_xlabel("decision number (hold k events)")
    axes[0][0].set_ylabel("cumulative return")
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Lower F1, more profit: the honest labels predict moves that can still be traded "
                 "(gradient boosting, all features)", x=0.02, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "equity_curves.png")
    plt.close(fig)


def fig_labels(shares: dict, sample: dict, out: Path) -> None:
    ks = sorted(shares)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.7]})
    bottom = np.zeros(len(ks))
    for name, col in (("up", "#2f855a"), ("stationary", "#a0aec0"), ("down", "#c53030")):
        vals = np.array([shares[k][name] for k in ks])
        a1.bar([str(k) for k in ks], vals, bottom=bottom, color=col, label=name)
        bottom += vals
    a1.set_xlabel("horizon k (events)")
    a1.set_ylabel("share of test labels (%)")
    a1.set_title("Longer horizons: fewer 'stationary' labels", loc="left", fontsize=10)
    a1.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    mid, lab = np.array(sample["mid"]), np.array(sample["label_k10"])
    x = np.arange(len(mid))
    a2.plot(x, mid, color="black", linewidth=0.7)
    for v, col, name in ((0, "#2f855a", "label: up"), (2, "#c53030", "label: down")):
        a2.scatter(x[lab == v], mid[lab == v], s=3, color=col, label=name)
    a2.legend(frameon=False, fontsize=8, loc="upper left", markerscale=3)
    a2.set_title("One stock, first 1,500 test events, labels at k = 10", loc="left", fontsize=10)
    a2.set_xlabel("event")
    a2.set_ylabel("mid-price (normalised)")
    fig.tight_layout()
    fig.savefig(out / "labels.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--note", default="")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    assets, docs = root / "assets", root / "docs"
    assets.mkdir(exist_ok=True)
    docs.mkdir(exist_ok=True)

    runs = collect(Path(a.results))
    shares, sample = label_stats(Path(a.data_dir)) if a.data_dir else ({}, {})
    lag = label_lag(Path(a.data_dir)) if a.data_dir else {}
    fig_label_test(runs, assets)
    fig_equity(runs, assets)
    if shares:
        fig_labels(shares, sample, assets)
        fig_lag(lag, assets)

    data = {"generated": date.today().isoformat(), "note": a.note, "paper_f1": PAPER_F1,
            "runs": runs, "label_shares": shares, "mid_sample": sample, "label_lag": lag}
    (docs / "data.js").write_text("window.DLAB = " + json.dumps(data, separators=(",", ":")) + ";\n")
    # bust browser caches: point index.html at this build's data.js
    import re
    import time
    index = docs / "index.html"
    if index.exists():
        index.write_text(re.sub(r'src="data\.js(\?v=[^"]*)?"', f'src="data.js?v={int(time.time())}"', index.read_text()))
    print(f"{len(runs)} runs -> docs/data.js, figures -> {assets}")


if __name__ == "__main__":
    main()
