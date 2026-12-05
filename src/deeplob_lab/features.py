"""Hand-built order book features for the classical baselines.

Column order of the 40 FI-2010 features, per level i = 1..10:
  [ask price_i, ask volume_i, bid price_i, bid volume_i]
Checked on the real files: ask_1 > bid_1, ask_2 >= ask_1 and bid_2 <= bid_1 at every event.
FI-2010 values are already normalised, so these are relative, not raw, quantities.
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "spread", "imbalance_l1", "imbalance_l1_5", "imbalance_l1_10",
    "ret_1", "ret_5", "ret_10", "ret_50", "ret_99", "volatility",
]


def _levels(x: np.ndarray):
    lv = x.reshape(len(x), 10, 4)
    return lv[..., 0], lv[..., 1], lv[..., 2], lv[..., 3]  # ask_p, ask_v, bid_p, bid_v


def mid_price(x: np.ndarray) -> np.ndarray:
    ask_p, _, bid_p, _ = _levels(x)
    return (ask_p[:, 0] + bid_p[:, 0]) / 2


def window_features(x: np.ndarray, T: int = 100, stride: int = 1) -> np.ndarray:
    """One feature row per window that ENDS at event t (t = T-1, T-1+stride, ...)."""
    ask_p, ask_v, bid_p, bid_v = _levels(x)
    mid = (ask_p[:, 0] + bid_p[:, 0]) / 2
    eps = 1e-9

    def imbalance(n: int) -> np.ndarray:
        b, a = bid_v[:, :n].sum(1), ask_v[:, :n].sum(1)
        return (b - a) / (b + a + eps)

    ends = np.arange(T - 1, len(x), stride)
    dmid = np.diff(mid, prepend=mid[0])
    rows = []
    for lag in (1, 5, 10, 50, T - 1):
        rows.append(mid[ends] - mid[ends - lag])
    # Rolling volatility of mid-price changes over the window, via cumulative sums.
    c1 = np.concatenate([[0.0], np.cumsum(dmid)])
    c2 = np.concatenate([[0.0], np.cumsum(dmid ** 2)])
    s1 = c1[ends + 1] - c1[ends + 1 - T]
    s2 = c2[ends + 1] - c2[ends + 1 - T]
    vol = np.sqrt(np.maximum(s2 / T - (s1 / T) ** 2, 0))
    feats = np.column_stack([
        (ask_p[:, 0] - bid_p[:, 0])[ends],
        imbalance(1)[ends], imbalance(5)[ends], imbalance(10)[ends],
        *rows, vol,
    ])
    return feats.astype(np.float32)


def window_labels(y: np.ndarray, T: int = 100, stride: int = 1) -> np.ndarray:
    return y[np.arange(T - 1, len(y), stride)]
