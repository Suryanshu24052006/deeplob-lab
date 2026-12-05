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
COLORS = {"all": "#2b6cb0", "returns": "#c05621", "book": "#718096"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def collect(results: Path) -> list[dict]:
    runs = []
    for f in sorted(results.glob("*/metrics.json")):
        r = json.loads(f.read_text())
        cfg = r["config"]
        if "run" in r:
            runs.append({"model": cfg["model"], "features": "raw order book", "k": cfg["horizon"],
                         "seed": cfg.get("seed", 0), "f1": r["test"]["f1_macro"], "acc": r["test"]["accuracy"],
                         "curve": r.get("curve"), "deep": True})
            continue
        for name in ("logreg", "gbm"):
            if name in r:
                runs.append({"model": name, "features": cfg.get("feature_set", "all"), "k": cfg["horizon"],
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


def fig_f1(runs: list[dict], out: Path) -> None:
    base = [r for r in runs if not r["deep"] and r["model"] == "gbm"]
    ks = sorted({r["k"] for r in base})
    if not ks:
        return
    fs = ["all", "returns", "book"]
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, f in enumerate(fs):
        vals = [next((r["f1"] for r in base if r["k"] == k and r["features"] == f), np.nan) for k in ks]
        bars = ax.bar(np.arange(len(ks)) + (i - 1) * width, vals, width, color=COLORS[f],
                      label={"all": "All 10 features", "returns": "Past returns only", "book": "Order book only"}[f])
        ax.bar_label(bars, fmt="%.1f", fontsize=8, label_type="center", color="white")
    for j, k in enumerate(ks):
        if k in PAPER_F1:
            ax.hlines(PAPER_F1[k], j - 1.6 * width, j + 1.6 * width, colors="black", linestyles="--", linewidth=1.2,
                      label="DeepLOB, paper" if j == 0 else None)
    ax.set_xticks(np.arange(len(ks)), [f"k = {k}" for k in ks])
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Past returns alone carry almost all of the baseline's skill", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=4, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(out / "f1_by_features.png")
    plt.close(fig)


def fig_equity(runs: list[dict], out: Path) -> None:
    sel = [r for r in runs if not r["deep"] and r["model"] == "gbm" and r["features"] == "all" and r["curve"]]
    if not sel:
        return
    fig, axes = plt.subplots(1, len(sel), figsize=(3.6 * len(sel), 3.2), squeeze=False)
    for ax, r in zip(axes[0], sorted(sel, key=lambda r: r["k"])):
        c = r["curve"]
        g, t = np.array(c["gross_cum"]), np.array(c["turnover_cum"])
        for cost, style in ((0, "-"), (0.5, "--"), (1, ":")):
            ax.plot(c["x"], g - t * cost / 1e4, style, color="#2b6cb0", label=f"{cost:g} bp cost")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(f"k = {r['k']}, F1 {r['f1']:.1f}", loc="left", fontsize=10)
        ax.set_xlabel("decision number (hold k events)")
    axes[0][0].set_ylabel("cumulative return")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("High F1 does not survive trading costs (gradient boosting, all features)", x=0.02, ha="left", fontsize=11)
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
    fig_f1(runs, assets)
    fig_equity(runs, assets)
    if shares:
        fig_labels(shares, sample, assets)

    data = {"generated": date.today().isoformat(), "note": a.note, "paper_f1": PAPER_F1,
            "runs": runs, "label_shares": shares, "mid_sample": sample}
    (docs / "data.js").write_text("window.DLAB = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"{len(runs)} runs -> docs/data.js, figures -> {assets}")


if __name__ == "__main__":
    main()
