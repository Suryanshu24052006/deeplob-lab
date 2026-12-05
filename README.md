# DeepLOB Lab

Reproduce **DeepLOB** (Zhang, Zohren & Roberts, *IEEE Transactions on Signal Processing*, 2019) on the
FI-2010 limit order book benchmark, then test the benchmark itself.

**Live dashboard:** https://suryanshu24052006.github.io/deeplob-lab/

## Main finding

The labels shipped with FI-2010 describe a price move that has **already started** when the
label is assigned. Recompute the labels from strictly future prices and the scores collapse:

![Label test](assets/label_test.png)

| Macro F1 (%), test days 8–10 | k = 10, shipped labels | k = 10, future-only | k = 50, shipped labels | k = 50, future-only |
| --- | --- | --- | --- | --- |
| DeepLOB, paper | 83.40 | – | 80.35 | – |
| Gradient boosting, 10 hand-built features | 76.89 | 44.58 | 82.08 | 44.36 |
| Gradient boosting, past returns only | 77.24 | 39.68 | 82.10 | 41.35 |
| Gradient boosting, order book only | 33.60 | 34.79 | 35.03 | 39.69 |
| Logistic regression, 10 features | 71.84 | 32.82 | 75.49 | 39.45 |
| DeepLOB, this repo (CPU budget, see below) | – | – | 68.40 | 42.33 |

Chance is 33.3 (three balanced classes). Future-only labels use the same smoothing as FI-2010:
`(mean of the next k mid-prices − current mid-price) / current mid-price`, with a threshold fitted on
the training days so the share of "stationary" matches the shipped labels. Full data: 254k training
events, 139k test events.

**How the lag was found.** For each shipped label, correlate it with that smoothed future return while
sliding the start of the return window. The correlation peaks *before* the labelled event: 2 events early
at k = 10, 4–5 at k = 50, 10–19 at k = 100 (same on training and test files). So the last few events in
a model's input already lie inside the move its label describes, and "past returns" features score
almost as well as everything combined.

![Label lag](assets/label_lag.png)

**And the honest labels trade better.** A model trained on future-only labels has about half the F1
but makes far more money in a simple backtest, because it predicts moves that have not happened yet:

![Equity curves](assets/equity_curves.png)

| Gradient boosting, all features | F1 | Gross return (sum) | Break-even cost per trade |
| --- | --- | --- | --- |
| k = 10, shipped labels | 76.89 | +0.013 | 0.03 bp |
| k = 10, future-only labels | 44.58 | +1.024 | 1.66 bp |
| k = 50, shipped labels | 82.08 | +0.056 | 0.30 bp |
| k = 50, future-only labels | 44.36 | +0.289 | 1.47 bp |

Trades fill at the mid-price, so a real spread of a few basis points would still erase these profits;
the point is the ranking, not the money.

**DeepLOB in this repo** was trained on CPU with every 5th training window and 6 epochs (one seed), so it
is under-trained (68.4 against the paper's 80.35 on shipped labels). With the same budget on
future-only labels it scores 42.33. `scripts/run_all.sh` and the Colab notebook run the full 3-seed
GPU version of every row, for both label types.

### What to say about it

FI-2010 is the standard benchmark for deep order-book models, and most papers report 80+ F1 on it.
This repo shows that much of that score can come from the alignment of the labels rather than from
forecasting: a 10-feature tree model matches DeepLOB on the shipped labels, and every model falls to
33–45 F1 (chance is 33) once the labels only use the future. Report results on both label types.

## Quick start

```bash
pip install -e ".[dev]"          # or: pip install -r requirements.txt
pytest                            # 11 fast tests, no data needed (also run in GitHub Actions)

# Smoke-test the whole pipeline on fake data (about a minute on CPU)
python scripts/make_synthetic.py --out data_synthetic
python -m deeplob_lab.baselines --data-dir data_synthetic --horizon 10
python -m deeplob_lab.train --data-dir data_synthetic --model deeplob --epochs 2 --num-workers 0

# Real data: ~56 MB download, ~940 MB unzipped
bash scripts/download_data.sh
python -m deeplob_lab.baselines --data-dir data --horizon 10
python -m deeplob_lab.baselines --data-dir data --horizon 10 --labels future   # the label test
python -m deeplob_lab.train --data-dir data --model deeplob --horizon 10      # use a GPU (Colab/Kaggle T4)
python -m deeplob_lab.train --data-dir data --model transformer --horizon 10
bash scripts/run_all.sh          # every run the results table needs, then the summary
python scripts/build_site.py --results results --data-dir data   # refresh README charts + dashboard
```

On a GPU add `--amp` (mixed precision). `notebooks/colab_quickstart.ipynb` runs all of this on a free
Colab T4. Training uses Adam, gradient clipping, a plateau learning-rate schedule and early stopping.

Each run writes `results/<run>/metrics.json`: config, training curve, test accuracy, macro precision,
recall and F1, per-class F1, confusion matrix, and the backtest at 0, 0.5, 1 and 2 bp costs.
Use `--max-cols 30000` for a quick run on a slice of each file, and `--train-stride 5` to train on
every 5th window on a CPU. Inputs are z-scored with statistics from the training days only
(`--normalize none` turns this off; without it DeepLOB collapsed to one class on CPU).

## Layout

```
src/deeplob_lab/
  data.py       FI-2010 loading, chronological split, lazy windows, future-only labels
  models.py     DeepLOB (conv blocks + inception + LSTM) and a small Transformer; both return logits
  features.py   spread, order imbalance (levels 1, 1-5, 1-10), recent returns, volatility
  baselines.py  logistic regression and gradient boosting on those features
  train.py      training loop with early stopping, test metrics and backtest
  metrics.py    accuracy, macro P/R/F1, per-class F1, confusion matrix
  backtest.py   long/flat/short on predictions, holding period, costs, stock-boundary masking
  summarize.py  all results/*/metrics.json -> one markdown table
scripts/        download_data.sh, make_synthetic.py, run_all.sh, build_site.py (charts + dashboard data)
docs/           index.html + data.js: the GitHub Pages dashboard
assets/         README figures
notebooks/      colab_quickstart.ipynb
.github/        CI: pytest on every push
tests/          shape, alignment, logits, learning, features and backtest tests
```

## What was checked, and what to watch

- **Feature order** in the FI-2010 files is `[ask price, ask volume, bid price, bid volume]` per level:
  ask 1 > bid 1, ask 2 ≥ ask 1 and bid 2 ≤ bid 1 at every event of the real files.
- **Label rows** run from the shortest to the longest horizon (k = 10, 20, 30, 50, 100): the share of
  "stationary" labels falls from 67% to 27% across the five rows. Label 1 = up, 2 = stationary, 3 = down.
- **Stock boundaries:** each file joins five stocks end to end, so the mid-price jumps four times per file.
  The backtest skips returns above 5%; without that it books fake profits or losses.
- **Memory:** windows are sliced on the fly. Building all 100-step windows up front copies the training
  data 100 times (about 4 GB).
- **Logits, not probabilities:** the authors' PyTorch notebook applies softmax inside the model and again
  inside `CrossEntropyLoss`. This repo returns logits, so the loss sees them once.
- **Label alignment:** see the main finding. Report every model on shipped and future-only labels,
  and always next to the `returns`-only baseline.
- **Holding period:** the backtest reports both one-event and k-event holding, so a k-event
  prediction is not judged on a one-event return.
- **Backtest caveats:** prices are normalised (profit is not money), trades happen at the mid-price, and
  one position per event is unrealistic turnover. Treat it as a relative comparison between models.

## Next steps

1. Full GPU runs of DeepLOB and the Transformer, 3 seeds, both label types (`scripts/run_all.sh`).
2. Setup 1 walk-forward evaluation (train on days 1..i, test on day i+1).
3. Recent crypto order book data from an exchange API, to test on an unseen market.
4. Sensitivity analysis: which levels and features drive the predictions.

## References

- Zhang, Zohren & Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, arXiv:1808.03668.
- Ntakaris et al., *Benchmark dataset for mid-price forecasting of limit order book data with machine
  learning methods*, Journal of Forecasting, 2018 (FI-2010). Check the dataset licence before redistributing it.
