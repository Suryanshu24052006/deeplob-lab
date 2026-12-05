import numpy as np
import torch

from deeplob_lab.backtest import backtest
from deeplob_lab.data import LOBWindows, split_matrix
from deeplob_lab.features import FEATURE_NAMES, window_features, window_labels
from deeplob_lab.models import DeepLOB, LOBTransformer


def fake_matrix(n=400, seed=0):
    rng = np.random.default_rng(seed)
    lob = rng.normal(size=(40, n)).astype(np.float32)
    extra = np.zeros((104, n), np.float32)
    labels = rng.integers(1, 4, (5, n)).astype(np.float32)
    return np.vstack([lob, extra, labels])


def test_split_and_labels():
    x, y = split_matrix(fake_matrix(), horizon=10)
    assert x.shape == (400, 40)
    assert set(np.unique(y)) <= {0, 1, 2}


def test_window_alignment():
    x, y = split_matrix(fake_matrix(), horizon=50)
    ds = LOBWindows(x, y, T=100)
    assert len(ds) == 301
    w, label = ds[0]
    assert w.shape == (1, 100, 40)
    assert torch.equal(w[0, -1], torch.from_numpy(x[99]))   # window ends at event 99
    assert label.item() == y[99]                              # label of the last event
    assert np.array_equal(ds.labels(), y[99:])


def test_models_return_logits():
    xb = torch.randn(8, 1, 100, 40)
    for m in (DeepLOB(), LOBTransformer()):
        out = m(xb)
        assert out.shape == (8, 3)
        assert not torch.allclose(out.sum(1), torch.ones(8))  # raw logits, not probabilities


def test_one_training_step_reduces_loss_on_a_fixed_batch():
    torch.manual_seed(0)
    m, xb, yb = DeepLOB(), torch.randn(16, 1, 100, 40), torch.randint(0, 3, (16,))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = None
    for _ in range(15):
        opt.zero_grad()
        loss = loss_fn(m(xb), yb)
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < first


def test_features_shape():
    x, y = split_matrix(fake_matrix(), horizon=10)
    f = window_features(x, T=100, stride=1)
    assert f.shape == (301, len(FEATURE_NAMES))
    assert len(window_labels(y, 100, 1)) == 301
    assert np.isfinite(f).all()


def test_backtest_costs_reduce_profit_and_perfect_foresight_wins():
    mid = np.array([1.0, 1.01, 1.0, 1.02, 1.01])
    perfect = np.array([0, 2, 0, 2, 1])  # up, down, up, down, flat
    free, costly = backtest(mid, perfect, 0.0), backtest(mid, perfect, 10.0)
    assert free["gross_return"] > 0
    assert costly["net_return"] < free["net_return"]
    assert free["hit_rate"] == 1.0


def test_backtest_skips_stock_boundaries():
    mid = np.array([1.0, 1.001, 5.0, 5.005])       # 1.001 -> 5.0 is a stock boundary, not a trade
    res = backtest(mid, np.array([0, 0, 0, 1]), 0.0)
    assert res["boundaries_skipped"] == 1
    assert res["gross_return"] < 0.01


def test_baseline_feature_sets_and_summary(tmp_path):
    import json, subprocess, sys
    from deeplob_lab.baselines import FEATURE_SETS
    from deeplob_lab.features import FEATURE_NAMES
    assert sorted(FEATURE_SETS["returns"] + FEATURE_SETS["book"]) == list(range(len(FEATURE_NAMES)))

    from deeplob_lab.summarize import collect, to_markdown
    bt = [{"cost_bps": c, "net_return": 0.01 - c * 0.01} for c in (0.0, 0.5, 1.0, 2.0)]
    for seed, f1 in ((0, 70.0), (1, 72.0)):
        d = tmp_path / f"deeplob_k10_seed{seed}"
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({
            "run": d.name, "config": {"model": "deeplob", "horizon": 10, "seed": seed},
            "test": {"f1_macro": f1, "accuracy": 75.0}, "backtest": bt}))
    rows = collect(tmp_path)
    md = to_markdown(rows)
    assert len(rows) == 2 and "71.00 ± 1.00" in md and "| 1 |" in md   # break-even at 1 bp


def test_backtest_hold_period():
    mid = np.linspace(1.0, 1.1, 21)             # steady uptrend
    res = backtest(mid, np.zeros(21, dtype=int), 0.0, hold=5)
    assert res["hold"] == 5 and res["trades"] == 1 and res["gross_return"] > 0


def test_equity_curve_matches_backtest():
    from deeplob_lab.backtest import equity_curve
    rng = np.random.default_rng(1)
    mid = 1 + np.cumsum(rng.normal(0, 1e-3, 500))
    pred = rng.integers(0, 3, 500)
    c = equity_curve(mid, pred, hold=10, points=50)
    b = backtest(mid, pred, 1.0, hold=10)
    net_from_curve = c["gross_cum"][-1] - c["turnover_cum"][-1] * 1.0 / 1e4
    assert abs(net_from_curve - b["net_return"]) < 1e-5


def test_future_labels_use_only_later_prices_and_skip_boundaries():
    from deeplob_lab.data import future_labels, future_returns, matched_alpha
    rng = np.random.default_rng(0)
    n, k = 600, 10
    mid = 1.0 + np.cumsum(rng.normal(0, 1e-3, n))
    mid[300:] += 1.0  # a stock boundary: a jump far above 5 %
    x = np.zeros((n, 40), dtype=np.float32)
    x[:, 0], x[:, 2] = mid + 1e-4, mid - 1e-4
    r, valid = future_returns(x, k)
    t = 50
    assert np.isclose(r[t], (mid[t + 1:t + k + 1].mean() - mid[t]) / mid[t], rtol=1e-4)
    # rescaling prices at or before t leaves every later return unchanged
    x2 = x.copy(); x2[:t + 1, [0, 2]] *= 1.01
    assert np.allclose(future_returns(x2, k)[0][t + 1:n - k][valid[t + 1:n - k]],
                       r[t + 1:n - k][valid[t + 1:n - k]], atol=1e-6)
    # windows crossing the jump between events 299 and 300, and the last k events, are invalid
    assert not valid[295] and not valid[289 + k] and valid[300] and not valid[n - 1]
    alpha = matched_alpha(x, k, 0.4)
    y = future_labels(x, k, alpha)
    assert set(np.unique(y)) <= {-1, 0, 1, 2}
    assert abs(np.mean(y[y >= 0] == 1) - 0.4) < 0.05
    ds = LOBWindows(x, y, T=100, stride=3)
    assert (ds.labels() >= 0).all() and len(ds) == len(np.flatnonzero(y[99:] >= 0)[::3])
