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


def load_split(data_dir: str | Path, horizon: int, val_frac: float = 0.2,
               max_cols: int | None = None):
    """Chronological train/val split of days 1-7, and days 8-10 as test.

    The validation block is the LAST part of the training period, never a random sample,
    so no future information leaks into model selection.
    """
    data_dir = Path(data_dir)
    train = load_matrix(data_dir / TRAIN_FILE, max_cols)
    cut = int(train.shape[1] * (1 - val_frac))
    tr, va = train[:, :cut], train[:, cut:]
    test = np.hstack([load_matrix(data_dir / f, max_cols) for f in TEST_FILES])
    return split_matrix(tr, horizon), split_matrix(va, horizon), split_matrix(test, horizon)


class LOBWindows(Dataset):
    """Windows of the last T events, built lazily.

    Materialising every window would copy the data T times (about 4 GB for the training
    days at T=100), so each item slices the shared array instead.
    The label of a window is the label of its LAST event.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, T: int = 100):
        if len(x) < T:
            raise ValueError(f"need at least T={T} events, got {len(x)}")
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.T = T

    def __len__(self) -> int:
        return len(self.x) - self.T + 1

    def __getitem__(self, i: int):
        window = self.x[i:i + self.T]          # (T, 40)
        return window.unsqueeze(0), self.y[i + self.T - 1]  # (1, T, 40), scalar

    def labels(self) -> np.ndarray:
        return self.y[self.T - 1:].numpy()


def class_weights(y: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights, for imbalanced horizons."""
    counts = np.bincount(y, minlength=3).astype(np.float64)
    w = counts.sum() / (3 * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)
