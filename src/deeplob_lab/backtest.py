"""A deliberately simple backtest: does a better classifier make more money after costs?

Rules: predicted up -> hold +1, predicted down -> hold -1, stationary -> flat.
The position chosen at event t earns the mid-price change from t to t+1.
Every change of position pays `cost_bps` basis points per unit traded.

Caveats to state in the README:
- FI-2010 prices are normalised, so the profit is in normalised units, not money.
- Trading at the mid-price ignores the spread; the cost term is a stand-in for it.
- One position per event is far more turnover than a real desk would accept.
- Each FI-2010 file joins five stocks end to end, so the mid-price jumps where one stock ends
  and the next begins. Returns larger than `max_abs_ret` are treated as those boundaries
  and excluded; without this the backtest books fake profits or losses on the jumps.
"""
from __future__ import annotations

import numpy as np

SIGNAL = np.array([1, 0, -1])  # class 0 up, 1 stationary, 2 down


def backtest(mid: np.ndarray, pred: np.ndarray, cost_bps: float = 1.0, max_abs_ret: float = 0.05,
             hold: int = 1) -> dict:
    """`mid` and `pred` must be aligned: pred[i] is decided at the event whose mid is mid[i].

    hold = 1 re-decides at every event. hold = k decides every k events and keeps the position
    for k events, matching a k-event prediction horizon.
    """
    if len(mid) != len(pred):
        raise ValueError("mid and pred must have the same length")
    if hold < 1 or len(mid) <= hold:
        raise ValueError("hold must be >= 1 and shorter than the series")
    idx = np.arange(0, len(mid) - hold, hold)
    pos = SIGNAL[pred[idx]].astype(np.float64)
    ret = (mid[idx + hold] - mid[idx]) / np.maximum(np.abs(mid[idx]), 1e-9)
    boundary = np.abs(ret) > max_abs_ret
    ret[boundary] = 0.0
    gross = pos * ret
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = gross - turnover * cost_bps / 1e4
    equity = np.cumsum(net)
    drawdown = equity - np.maximum.accumulate(equity)
    std = net.std()
    active = pos != 0
    return {
        "cost_bps": cost_bps,
        "hold": hold,
        "boundaries_skipped": int(boundary.sum()),
        "gross_return": float(gross.sum()),
        "net_return": float(net.sum()),
        "trades": int((turnover > 0).sum()),
        "hit_rate": float(np.mean(gross[active] > 0)) if active.any() else 0.0,
        "max_drawdown": float(drawdown.min()),
        "sharpe_per_period": float(net.mean() / std) if std > 0 else 0.0,
    }


def equity_curve(mid: np.ndarray, pred: np.ndarray, hold: int = 1, max_abs_ret: float = 0.05,
                 points: int = 400) -> dict:
    """Cumulative gross return and cumulative turnover, downsampled to about `points` values.

    Net equity at any cost c (bp) is then gross_cum - turnover_cum * c / 1e4, so a chart can
    re-price the strategy for any cost without the raw predictions.
    """
    idx = np.arange(0, len(mid) - hold, hold)
    pos = SIGNAL[pred[idx]].astype(np.float64)
    ret = (mid[idx + hold] - mid[idx]) / np.maximum(np.abs(mid[idx]), 1e-9)
    ret[np.abs(ret) > max_abs_ret] = 0.0
    gross = np.cumsum(pos * ret)
    turn = np.cumsum(np.abs(np.diff(np.concatenate([[0.0], pos]))))
    step = max(1, len(gross) // points)
    keep = np.unique(np.append(np.arange(0, len(gross), step), len(gross) - 1))
    return {"hold": hold, "x": keep.tolist(),
            "gross_cum": np.round(gross[keep], 6).tolist(), "turnover_cum": turn[keep].tolist()}
