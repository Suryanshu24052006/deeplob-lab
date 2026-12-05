# DeepLOB Lab

![tests](https://github.com/Suryanshu24052006/deeplob-lab/actions/workflows/ci.yml/badge.svg)
[![dashboard](https://img.shields.io/badge/live-dashboard-2b6cb0)](https://suryanshu24052006.github.io/deeplob-lab/)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Suryanshu24052006/deeplob-lab/blob/main/notebooks/colab_quickstart.ipynb)

DeepLOB (Zhang, Zohren & Roberts, 2019) reproduced in PyTorch on FI-2010, the standard benchmark for
deep learning on limit order books, plus a test of how much of the benchmark's score is real forecasting.

**In 30 seconds**
- FI-2010's labels lag the price by 2–19 events, so a model's newest inputs already hold part of the answer.
- With labels rebuilt from strictly future prices, F1 at k = 50 falls **82 → 44** (gradient boosting)
  and **68 → 42** (DeepLOB, trained here). Chance is 33.
- The lower-F1 models trade **better**: at k = 10, break-even cost rises from 0.03 to 1.66 bp per trade.
- PyTorch models, classical baselines, a cost-aware backtest, 11 tests with CI, and a
  [live dashboard](https://suryanshu24052006.github.io/deeplob-lab/).

## The label test

Every model is trained and tested twice: with the labels shipped in FI-2010, and with labels recomputed
from prices strictly after each event (same smoothing, same class balance).

![Label test](assets/label_test.png)

| Macro F1 (%), test days 8–10 | k = 10, shipped | k = 10, future-only | k = 50, shipped | k = 50, future-only |
| --- | --- | --- | --- | --- |
| DeepLOB, as reported in the paper | 83.40 | – | 80.35 | – |
| Gradient boosting, 10 features | 76.89 | 44.58 | 82.08 | 44.36 |
| Gradient boosting, past returns only | 77.24 | 39.68 | 82.10 | 41.35 |
| Gradient boosting, order book only | 33.60 | 34.79 | 35.03 | 39.69 |
| Logistic regression, 10 features | 71.84 | 32.82 | 75.49 | 39.45 |
| DeepLOB, this repo (CPU budget, see limits) | – | – | 68.40 | 42.33 |

**Why it happens.** Correlate each shipped label with the smoothed future return while sliding the start
of that return window. The correlation peaks *before* the labelled event: 2 events early at k = 10,
4–5 at k = 50, 10–19 at k = 100, on both training and test files.

![Label lag](assets/label_lag.png)

**Lower F1, more profit.** The future-label model predicts moves that have not happened yet, so it
trades better despite half the F1:

![Equity curves](assets/equity_curves.png)

| Gradient boosting, all features | F1 | Gross return (sum) | Break-even cost per trade |
| --- | --- | --- | --- |
| k = 10, shipped labels | 76.89 | +0.013 | 0.03 bp |
| k = 10, future-only labels | 44.58 | +1.024 | 1.66 bp |
| k = 50, shipped labels | 82.08 | +0.056 | 0.30 bp |
| k = 50, future-only labels | 44.36 | +0.289 | 1.47 bp |

**How the comparison was kept fair**
- Chronological split: train on days 1–7, validate on the end of that block, test on days 8–10.
- Future-only threshold fitted on training days so the share of "stationary" matches the shipped labels.
- Labels and trades that cross one of the four stock boundaries in each file are skipped.
- Inputs z-scored with training-day statistics only.

**Related work.** The LOBCAST benchmark (Prata et al., 2024) found that most deep models overfit FI-2010
and score much lower on unseen stocks. The label test here gives one concrete reason the FI-2010 scores
are inflated.

## Limits

- DeepLOB was trained on CPU: every 5th training window, at most 6 epochs, one seed. It is under-trained
  (68 vs the paper's 80 on shipped labels); the baselines carry the main result.
- The Transformer in `models.py` is implemented and tested but not yet evaluated.
- Trades fill at the mid-price on normalised prices, so profits rank models; they are not money.

## Quick start

```bash
pip install -e ".[dev]" && pytest        # 11 tests, no data needed
bash scripts/download_data.sh            # FI-2010, ~56 MB
python -m deeplob_lab.baselines --data-dir data --horizon 50                   # shipped labels
python -m deeplob_lab.baselines --data-dir data --horizon 50 --labels future   # the label test
python -m deeplob_lab.train --data-dir data --model deeplob --horizon 50 --labels future --amp   # GPU
python scripts/build_site.py --results results --data-dir data                 # charts + dashboard
```

`notebooks/colab_quickstart.ipynb` runs the GPU version on a free Colab T4. Each run writes
`results/<run>/metrics.json` (config, training curve, F1, confusion matrix, backtest at 0–2 bp).

## Layout

```
src/deeplob_lab/  data.py (loading, time split, windows, future-only labels)   models.py (DeepLOB, Transformer)
                  features.py   baselines.py   train.py   backtest.py   metrics.py   summarize.py
scripts/          download_data.sh   run_all.sh   build_site.py (charts + dashboard)
docs/             GitHub Pages dashboard        results/  every metrics.json behind the tables
tests/            shapes, window alignment, label leakage, learning, backtest
```

## Questions this project prepares you for

- **How did you find the label problem?** Past returns alone matched DeepLOB, which is suspicious.
  Sliding the label's return window showed the best match starts 2–19 events *before* the labelled event.
- **Is it not just a harder task?** Class balance is matched, the order-book-only model does not drop
  (33.6 → 34.8 F1 at k = 10), and the honest-label model makes more money.
- **Why does F1 disagree with profit?** F1 rewards naming a move even after it has happened; a trade only
  earns the part still to come.
- **Why split by time?** Neighbouring windows overlap almost completely; a random split leaks near-copies.
- **What is break-even cost?** Gross return divided by turnover: the per-trade cost at which profit hits zero.
- **What would you do next?** Full GPU runs with 3 seeds, evaluate the Transformer, and test on a newer
  market (for example crypto order books) where labels can be built correctly from the start.

## Resume bullets

- Reproduced DeepLOB (CNN-LSTM, PyTorch) on FI-2010 limit order book data and showed the benchmark's labels
  lag the price by 2–19 events; with leak-free labels F1 fell from 82 to 44 (boosting) and 68 to 42
  (DeepLOB), while break-even trading cost rose over 50× (0.03 → 1.66 bp).
- Built the evaluation stack: 10-feature baselines, a cost-aware backtest with stock-boundary masking,
  11 tests with CI, and a live Chart.js dashboard on GitHub Pages.

## References

- Zhang, Zohren & Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, IEEE TSP 2019 (arXiv:1808.03668).
- Ntakaris et al., *Benchmark dataset for mid-price forecasting of limit order book data*, Journal of Forecasting 2018 (FI-2010). Check the dataset licence before redistributing it.
- Prata et al., *LOB-Based Deep Learning Models for Stock Price Trend Prediction: A Benchmark Study*, Artificial Intelligence Review 2024 (arXiv:2308.01915).
