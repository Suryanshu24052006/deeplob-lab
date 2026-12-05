"""Collect every results/*/metrics.json into one markdown table (mean ± std over seeds).

  python -m deeplob_lab.summarize --results results
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _break_even(trades: list[dict]) -> str:
    """Lowest tested cost (bp) at which net return is no longer positive (longest holding period)."""
    hold = max(t.get("hold", 1) for t in trades)
    trades = [t for t in trades if t.get("hold", 1) == hold]
    for t in sorted(trades, key=lambda t: t["cost_bps"]):
        if t["net_return"] <= 0:
            return f"{t['cost_bps']:g}"
    return f">{max(t['cost_bps'] for t in trades):g}"


def collect(results_dir: str | Path) -> list[dict]:
    rows = []
    for f in sorted(Path(results_dir).glob("*/metrics.json")):
        r = json.loads(f.read_text())
        cfg = r["config"]
        if "run" in r:  # deep model run
            entries = [(cfg["model"], r)]
        else:           # baselines file holds two models
            fs = cfg.get("feature_set", "all")
            entries = [(f"{name} ({fs} features)", r[name]) for name in ("logreg", "gbm") if name in r]
        for name, res in entries:
            hold = max(t.get("hold", 1) for t in res["backtest"])
            at1 = next((t for t in res["backtest"] if t["cost_bps"] == 1.0 and t.get("hold", 1) == hold),
                       res["backtest"][0])
            rows.append({"model": name, "horizon": cfg["horizon"], "labels": cfg.get("labels", "fi2010"),
                         "seed": cfg.get("seed", 0),
                         "f1": res["test"]["f1_macro"], "acc": res["test"]["accuracy"],
                         "net_1bp": at1["net_return"], "break_even": _break_even(res["backtest"])})
    return rows


def to_markdown(rows: list[dict]) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["horizon"], r.get("labels", "fi2010"))].append(r)
    lines = ["| Model | k | Labels | Runs | Macro F1 | Accuracy | Net return at 1 bp, held k events | Break-even cost (bp) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (model, k, lab), g in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        f1, acc = np.array([x["f1"] for x in g]), np.array([x["acc"] for x in g])
        net = np.mean([x["net_1bp"] for x in g])
        be = ", ".join(sorted({x["break_even"] for x in g}))
        pm = lambda v: f"{v.mean():.2f} ± {v.std():.2f}" if len(v) > 1 else f"{v.mean():.2f}"
        lines.append(f"| {model} | {k} | {lab} | {len(g)} | {pm(f1)} | {pm(acc)} | {net:+.4f} | {be} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> str:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    a = p.parse_args(argv)
    md = to_markdown(collect(a.results))
    (Path(a.results) / "summary.md").write_text(md)
    print(md)
    return md


if __name__ == "__main__":
    main()
