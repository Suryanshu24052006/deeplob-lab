#!/usr/bin/env bash
# Downloads FI-2010 (NoAuction, DecPre normalisation) as packaged in the DeepLOB authors' repository.
# About 56 MB compressed, about 940 MB unzipped. Check the FI-2010 licence before redistributing.
set -euo pipefail
mkdir -p data
cd data
if [ ! -f data.zip ]; then
  curl -L -o data.zip https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip
fi
unzip -n data.zip
ls -lh
