# DeepLOB Lab

Reproduce **DeepLOB** (Zhang, Zohren & Roberts, *IEEE Transactions on Signal Processing*, 2019) on the
FI-2010 limit order book benchmark, compare it with a small Transformer and two classical baselines,
and test whether better predictions survive trading costs.

> Status: starter code. Every number below marked "to fill" comes from your own runs.

## Results (FI-2010, Setup 2: train days 1–7, test days 8–10)

| Model | k = 10 F1 | k = 20 F1 | k = 50 F1 | Net return at 1 bp, held k events |
| --- | --- | --- | --- | --- |
| DeepLOB, paper | 83.40 | 72.82 | 80.35 | not reported |
| DeepLOB, this repo | to fill | to fill | to fill | to fill |
| Transformer, this repo | to fill | to fill | to fill | to fill |
| Gradient boosting, hand-built features | to fill | to fill | to fill | to fill |
| Logistic regression, hand-built features | to fill | to fill | to fill | to fill |

F1 is macro F1 in %. Paper figures: Table of Setup 2 results in arXiv:1808.03668.
`python -m deeplob_lab.summarize` builds this table (mean ± std over seeds) from `results/`.

### First findings (first 30,000 events of each file, 6 Dec 2026)

**Live dashboard:** https://suryanshu24052006.github.io/deeplob-lab/ (interactive charts, cost slider)

![F1 by feature set](assets/f1_by_features.png)

| Gradient boosting features | F1 at k = 10 | F1 at k = 50 |
| --- | --- | --- |
| All ten | 78.76 | 81.46 |
| Past returns and volatility only | 78.89 | 81.36 |
| Spread and order imbalance only | 35.19 | 30.46 |
| DeepLOB, as reported in the paper | 83.40 | 80.35 |

Past price moves alone match the full feature set, and at k = 50 a tree model on ten features
already matches the paper's DeepLOB. That is consistent with FI-2010's smoothed labels rewarding
moves that have just happened (see the price chart below); check the label formula in
Ntakaris et al. (2018) and repeat on the full data before quoting it.

![Equity curves](assets/equity_curves.png)

High F1 does not mean profit: at k = 10 the strategy loses money even before costs, and at k = 50
its small gross gain disappears above about 0.2 bp per trade.

![Labels](assets/labels.png)

## Quick start

```bash
pip install -e ".[dev]"          # or: pip install -r requirements.txt
pytest                            # 10 fast tests, no data needed (also run in GitHub Actions)

# Smoke-test the whole pipeline on fake data (about a minute on CPU)
python scripts/make_synthetic.py --out data_synthetic
python -m deeplob_lab.baselines --data-dir data_synthetic --horizon 10
python -m deeplob_lab.train --data-dir data_synthetic --model deeplob --epochs 2 --num-workers 0

# Real data: ~56 MB download, ~940 MB unzipped
bash scripts/download_data.sh
python -m deeplob_lab.baselines --data-dir data --horizon 10
python -m deeplob_lab.train --data-dir data --model deeplob --horizon 10      # use a GPU (Colab/Kaggle T4)
python -m deeplob_lab.train --data-dir data --model transformer --horizon 10
bash scripts/run_all.sh          # every run the results table needs, then the summary
python scripts/build_site.py --results results --data-dir data   # refresh README charts + dashboard
```

On a GPU add `--amp` (mixed precision). `notebooks/colab_quickstart.ipynb` runs all of this on a free
Colab T4. Training uses Adam, gradient clipping, a plateau learning-rate schedule and early stopping.

Each run writes `results/<run>/metrics.json`: config, training curve, test accuracy, macro precision,
recall and F1, per-class F1, confusion matrix, and the backtest at 0, 0.5, 1 and 2 bp costs.
Use `--max-cols 30000` for a quick run on a slice of each file.

## Layout

```
src/deeplob_lab/
  data.py       FI-2010 loading, chronological train/val/test split, lazy 100-step windows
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
- **Strong simple baselines:** see the first finding above. Always report the `returns`-only baseline
  next to any deep model: the gap between them is the real forecasting skill.
- **Holding period:** the backtest reports both one-event and k-event holding, so a k-event
  prediction is not judged on a one-event return.
- **Backtest caveats:** prices are normalised (profit is not money), trades happen at the mid-price, and
  one position per event is unrealistic turnover. Treat it as a relative comparison between models.

## Next steps

1. Full runs for k = 10, 20, 50 on a GPU; fill the results table with 3 seeds each.
2. Setup 1 walk-forward evaluation (train on days 1..i, test on day i+1).
3. Recent crypto order book data from an exchange API, to test on an unseen market.
4. Sensitivity analysis: which levels and features drive the predictions.

## References

- Zhang, Zohren & Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, arXiv:1808.03668.
- Ntakaris et al., *Benchmark dataset for mid-price forecasting of limit order book data with machine
  learning methods*, Journal of Forecasting, 2018 (FI-2010). Check the dataset licence before redistributing it.
