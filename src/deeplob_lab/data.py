"""FI-2010 loading and on-the-fly windowing.

FI-2010 text files store one feature per ROW and one event per COLUMN:
  rows 0..39   -> the 40 raw LOB features (10 levels x ask price, ask volume, bid price, bid volume)
  last 5 rows  -> labels for 5 prediction horizons, values 1 (up), 2 (stationary), 3 (down)

Checked on the real files: the share of "stationary" labels falls steadily from the first to the
last label row, consistent with horizons k = 10, 20, 30, 50, 100 in that order; and within each
stock's segment, label 1 is followed by rises and label 3 by falls more often than not.
Each file concatenates five stocks, so consecutive events can cross a stock boundary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

N_LOB_FEATURES = 40
HORIZON_ROW = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}  # index into the last 5 rows
CLASS_NAMES = ["up", "stationary", "down"]

TRAIN_FILE = "Train_Dst_NoAuction_DecPre_CF_7.txt"           # days 1-7
TEST_FILES = [f"Test_Dst_NoAuction_DecPre_CF_{i}.txt" for i in (7, 8, 9)]  # days 8-10


def load_matrix(path: str | Path, max_cols: int | None = None) -> np.ndarray:
    """Load one FI-2010 file as a (features x events) float32 matrix."""
    usecols = range(max_cols) if max_cols is not None else None
    return np.loadtxt(path, dtype=np.float32, usecols=usecols, ndmin=2)


def split_matrix(mat: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (events x 40 LOB features, labels in {0,1,2}) for one horizon."""
    if horizon not in HORIZON_ROW:
        raise ValueError(f"horizon must be one of {sorted(HORIZON_ROW)}")
    x = np.ascontiguousarray(mat[:N_LOB_FEATURES, :].T)
    labels = mat[-5:, :].T[:, HORIZON_ROW[horizon]]
    y = labels.astype(np.int64) - 1  # 1/2/3 -> 0/1/2
    if y.min() < 0 or y.max() > 2:
        raise ValueError("unexpected label values; check the file format")
    return x, y


LABEL_KINDS = ("fi2010", "future")


def future_returns(x: np.ndarray, horizon: int, max_abs_ret: float = 0.05):
    """Smoothed future return anchored at the CURRENT event, and a validity mask.

    r_t = (mean(mid[t+1 .. t+k]) - mid[t]) / mid[t]

    Unlike the shipped FI-2010 labels (which line up best with this formula anchored a few
    events in the past, so the newest input events fall inside the label window), r_t uses
    only prices strictly after t. Events whose next k steps cross a stock boundary
    (a jump larger than max_abs_ret) or run past the end of the block are invalid.
    """
    mid = (x[:, 0].astype(np.float64) + x[:, 2]) / 2
    n, k = len(mid), horizon
    r = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    if n <= k:
        return r, valid
    cs = np.concatenate([[0.0], np.cumsum(mid)])
    t = np.arange(n - k)
    fut = (cs[t + k + 1] - cs[t + 1]) / k
    r[t] = (fut - mid[t]) / mid[t]
    jump = np.abs(np.diff(mid)) / np.maximum(np.abs(mid[:-1]), 1e-12) > max_abs_ret
    cj = np.concatenate([[0], np.cumsum(jump)])
    valid[t] = (cj[t + k] - cj[t]) == 0
    return r, valid


def future_labels(x: np.ndarray, horizon: int, alpha: float) -> np.ndarray:
    """Classes 0 up / 1 stationary / 2 down from future_returns; -1 marks invalid events."""
    r, valid = future_returns(x, horizon)
    y = np.full(len(x), -1, dtype=np.int64)
    rv = r[valid]
    y[valid] = np.where(rv > alpha, 0, np.where(rv < -alpha, 2, 1))
    return y


def matched_alpha(x: np.ndarray, horizon: int, stationary_share: float) -> float:
    """Threshold giving the same share of 'stationary' as FI-2010 has at this horizon,
    so the two label kinds are compared at equal class balance."""
    r, valid = future_returns(x, horizon)
    return float(np.quantile(np.abs(r[valid]), stationary_share))


def load_split(data_dir: str | Path, horizon: int, val_frac: float = 0.2,
               max_cols: int | None = None, labels: str = "fi2010"):
    """Chronological train/val split of days 1-7, and days 8-10 as test.

    The validation block is the LAST part of the training period, never a random sample,
    so no future information leaks into model selection.

    labels="fi2010" uses the labels shipped with the dataset; labels="future" recomputes them
    from prices strictly after each event (see future_returns), with the threshold fitted on
    the training block only. Invalid events carry label -1 and are skipped by LOBWindows.
    """
    if labels not in LABEL_KINDS:
        raise ValueError(f"labels must be one of {LABEL_KINDS}")
    data_dir = Path(data_dir)
    train = load_matrix(data_dir / TRAIN_FILE, max_cols)
    cut = int(train.shape[1] * (1 - val_frac))
    tests = [load_matrix(data_dir / f, max_cols) for f in TEST_FILES]
    tr, va = split_matrix(train[:, :cut], horizon), split_matrix(train[:, cut:], horizon)
    te_parts = [split_matrix(m, horizon) for m in tests]
    if labels == "future":
        alpha = matched_alpha(tr[0], horizon, float(np.mean(tr[1] == 1)))
        load_split.alpha = alpha
        tr = (tr[0], future_labels(tr[0], horizon, alpha))
        va = (va[0], future_labels(va[0], horizon, alpha))
        te_parts = [(x, future_labels(x, horizon, alpha)) for x, _ in te_parts]
    else:
        load_split.alpha = None
    te = (np.vstack([x for x, _ in te_parts]), np.concatenate([y for _, y in te_parts]))
    return tr, va, te


class LOBWindows(Dataset):
    """Windows of the last T events, built lazily.

    Materialising every window would copy the data T times (about 4 GB for the training
    days at T=100), so each item slices the shared array instead.
    The label of a window is the label of its LAST event.

    Windows whose label is -1 (invalid) are skipped; stride > 1 keeps every n-th window,
    which cuts training time on CPU while still covering the whole period.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, T: int = 100, stride: int = 1):
        if len(x) < T:
            raise ValueError(f"need at least T={T} events, got {len(x)}")
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.T = T
        self.idx = np.flatnonzero(y[T - 1:] >= 0)[::stride]  # window start positions

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, j: int):
        i = int(self.idx[j])
        window = self.x[i:i + self.T]          # (T, 40)
        return window.unsqueeze(0), self.y[i + self.T - 1]  # (1, T, 40), scalar

    def labels(self) -> np.ndarray:
        return self.y[self.T - 1:].numpy()[self.idx]


def class_weights(y: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights, for imbalanced horizons."""
    counts = np.bincount(y, minlength=3).astype(np.float64)
    w = counts.sum() / (3 * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)
