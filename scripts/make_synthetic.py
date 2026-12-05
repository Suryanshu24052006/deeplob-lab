"""Write small fake files in the FI-2010 layout, so the whole pipeline can be smoke-tested
without the 940 MB dataset. The labels are random, so expect chance-level scores (about 33%).

  python scripts/make_synthetic.py --out data_synthetic --events 3000
"""
import argparse
from pathlib import Path

import numpy as np

TRAIN = "Train_Dst_NoAuction_DecPre_CF_7.txt"
TESTS = [f"Test_Dst_NoAuction_DecPre_CF_{i}.txt" for i in (7, 8, 9)]


def fake(n: int, rng: np.random.Generator) -> np.ndarray:
    mid = 1 + np.cumsum(rng.normal(0, 1e-3, n))
    rows = []
    for lvl in range(10):
        gap = 1e-3 * (lvl + 1)
        rows += [mid + gap, rng.uniform(1, 100, n), mid - gap, rng.uniform(1, 100, n)]
    lob = np.vstack(rows)                              # 40 rows
    extra = rng.normal(0, 1, (104, n))                 # FI-2010 has 104 handcrafted rows we ignore
    labels = rng.integers(1, 4, (5, n)).astype(float)  # 5 horizons, values 1/2/3
    return np.vstack([lob, extra, labels])             # 149 rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data_synthetic")
    p.add_argument("--events", type=int, default=3000)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    np.savetxt(out / TRAIN, fake(a.events, rng), fmt="%.6f")
    for f in TESTS:
        np.savetxt(out / f, fake(a.events // 3, rng), fmt="%.6f")
    print(f"wrote 4 files to {out}/")
