#!/bin/sh
# Full pipeline; every step skips finished work, so it can be re-run after an interruption.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export PYTHONUNBUFFERED=1
$PY pilot.py
$PY select_lambda.py   # MNIST and ETTh1 weights, protocol_lambda.md
$PY train.py --datasets mnist --objectives jepa --dims 8 32 --seeds 11 23 37 51 71 --epochs 30
$PY evaluate.py --datasets mnist --dims 8 32 --seeds 11 23 37 51 71
sh sweep_etth1.sh
for seed in 11 23 37; do
  $PY train.py --datasets tiny --objectives ae jepa --dims 32 128 --seeds $seed --epochs 50
  $PY evaluate.py --datasets tiny --dims 32 128 --seeds $seed --probe-epochs 20
done
echo ALL DONE
