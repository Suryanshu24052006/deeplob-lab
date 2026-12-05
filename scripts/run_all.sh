#!/usr/bin/env bash
# Every run the results table needs: baselines and both deep models, 3 seeds, with the shipped
# FI-2010 labels and with future-only labels. On a free Colab/Kaggle T4 expect several hours;
# run one horizon per session if a session times out (e.g. HORIZONS="50" bash scripts/run_all.sh).
set -euo pipefail
DATA=${DATA:-data}
HORIZONS=${HORIZONS:-"10 50"}
for k in $HORIZONS; do
  for lab in fi2010 future; do
    for fs in all returns book; do
      python -m deeplob_lab.baselines --data-dir "$DATA" --horizon "$k" --feature-set "$fs" --labels "$lab"
    done
    for seed in 0 1 2; do
      python -m deeplob_lab.train --data-dir "$DATA" --model deeplob     --horizon "$k" --labels "$lab" --seed "$seed" --amp
      python -m deeplob_lab.train --data-dir "$DATA" --model transformer --horizon "$k" --labels "$lab" --seed "$seed" --amp
    done
  done
done
python -m deeplob_lab.summarize --results results
python scripts/build_site.py --results results --data-dir "$DATA"
