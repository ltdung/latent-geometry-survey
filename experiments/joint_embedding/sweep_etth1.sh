#!/bin/sh
# ETTh1 at the selected weight (run "main") and at every other weight (robustness only).
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export PYTHONUNBUFFERED=1
SEEDS="11 23 37 51 71"
$PY train.py --datasets etth1 --objectives jepa --dims 8 32 --seeds $SEEDS --epochs 30
$PY evaluate.py --datasets etth1 --dims 8 32 --seeds $SEEDS
for lam in 0.0002 0.001 0.005 0.02 0.1 0.5 12.5; do
  $PY train.py --datasets etth1 --objectives jepa --dims 8 32 --seeds $SEEDS --epochs 30 --lam $lam --run sweep_$lam
  $PY evaluate.py --datasets etth1 --dims 8 32 --seeds $SEEDS --run sweep_$lam
done
echo SWEEP DONE
