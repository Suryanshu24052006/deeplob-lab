#!/usr/bin/env bash
# Every run the results table needs: 3 horizons x 3 seeds for both deep models, plus baselines.
# On a free Colab/Kaggle T4, expect several hours in total; run horizons separately if a session times out.
set -euo pipefail
DATA=${DATA:-data}
for k in 10 20 50; do
  for fs in all returns book; do
    python -m deeplob_lab.baselines --data-dir "$DATA" --horizon "$k" --feature-set "$fs"
  done
  for seed in 0 1 2; do
    python -m deeplob_lab.train --data-dir "$DATA" --model deeplob     --horizon "$k" --seed "$seed" --amp
    python -m deeplob_lab.train --data-dir "$DATA" --model transformer --horizon "$k" --seed "$seed" --amp
  done
done
python -m deeplob_lab.summarize --results results
