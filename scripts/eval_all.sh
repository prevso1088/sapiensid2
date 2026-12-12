#!/usr/bin/env bash
# Reproduce all SapiensID 2.0 numbers of the paper. Usage: DATA_ROOT=/path/to/eval_sets bash scripts/eval_all.sh
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT to the folder prepared as in docs/datasets.md}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
OUT="${OUT:-results}"
python eval.py --eval configs/eval/body_reid.yaml      --data_root "$DATA_ROOT" --weights_dir "$WEIGHTS_DIR" --output "$OUT/body_reid"
python eval.py --eval configs/eval/face.yaml           --data_root "$DATA_ROOT" --weights_dir "$WEIGHTS_DIR" --output "$OUT/face"
python eval.py --eval configs/eval/ccvid_temporal.yaml --data_root "$DATA_ROOT" --weights_dir "$WEIGHTS_DIR" --output "$OUT/ccvid_T3"
for T in 1 5 7; do
  python eval.py --eval configs/eval/ccvid_temporal.yaml --temporal_window_size $T --data_root "$DATA_ROOT" --weights_dir "$WEIGHTS_DIR" --output "$OUT/ccvid_T$T"
done
python eval.py --eval configs/eval/ccpg_temporal.yaml  --data_root "$DATA_ROOT" --weights_dir "$WEIGHTS_DIR" --output "$OUT/ccpg"
