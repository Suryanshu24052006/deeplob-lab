"""Classical baselines on hand-built features: logistic regression and gradient boosting.

Example:
  python -m deeplob_lab.baselines --data-dir data --horizon 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backtest import backtest, equity_curve
from .data import load_split
from .features import FEATURE_NAMES, mid_price, window_features, window_labels

FEATURE_SETS = {
    "all": list(range(len(FEATURE_NAMES))),
    "returns": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("ret_") or n == "volatility"],
    "book": [i for i, n in enumerate(FEATURE_NAMES) if n == "spread" or n.startswith("imbalance")],
}
from .metrics import report


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--horizon", type=int, default=10, choices=[10, 20, 30, 50, 100])
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--stride", type=int, default=5, help="use every n-th training window (speed)")
    p.add_argument("--max-cols", type=int, default=None)
    p.add_argument("--feature-set", choices=["all", "returns", "book"], default="all",
                   help="returns = past mid-price changes only; book = spread and imbalance only. "
                        "If 'returns' alone scores close to 'all', the smoothed labels are doing much of the work.")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    (xtr, ytr), (xva, yva), (xte, yte) = load_split(a.data_dir, a.horizon, max_cols=a.max_cols)
    Xtr, Ytr = window_features(xtr, a.T, a.stride), window_labels(ytr, a.T, a.stride)
    Xva, Yva = window_features(xva, a.T), window_labels(yva, a.T)
    Xte, Yte = window_features(xte, a.T), window_labels(yte, a.T)
    cols = FEATURE_SETS[a.feature_set]
    Xtr, Xva, Xte = Xtr[:, cols], Xva[:, cols], Xte[:, cols]
    mids = mid_price(xte)[a.T - 1:]

    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "gbm": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                              early_stopping=True, random_state=0),
    }
    results = {}
    for name, m in models.items():
        m.fit(Xtr, Ytr)
        pred = m.predict(Xte)
        results[name] = {"val": report(Yva, m.predict(Xva)), "test": report(Yte, pred),
                         "backtest": [backtest(mids, pred, c, hold=h) for h in (1, a.horizon) for c in (0.0, 0.5, 1.0, 2.0)],
                         "curve": equity_curve(mids, pred, hold=a.horizon)}
        print(f"{name:7s} test acc {results[name]['test']['accuracy']}  F1 {results[name]['test']['f1_macro']}")

    out = Path(a.out) / f"baselines_{a.feature_set}_k{a.horizon}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"config": vars(a), **results}, indent=2))
    return results


if __name__ == "__main__":
    main()
