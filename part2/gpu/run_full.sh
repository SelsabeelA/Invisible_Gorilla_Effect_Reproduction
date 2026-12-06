#!/usr/bin/env bash
# Full Part II run on the local GPU: the LLM's code, unmodified (workspace/ is mounted read-only), on Part I's folds.
#   bash gpu/run_full.sh            # data prep (once) + folds 0 1 2 3 4
#   bash gpu/run_full.sh 0          # one fold
# Settings match Part I's run: 30 epochs, last-epoch checkpoint, batch 256 (as 2 x 128 with accumulation),
# seed 100+fold, dissimilar = black ink. Output: runs/fold<k>/results.csv (+ _grid, _delta) and runs/fold<k>.log
set -euo pipefail
cd "$(dirname "$0")/.."
P="$(pwd -W 2>/dev/null || pwd)"
export MSYS_NO_PATHCONV=1

docker build -q -t gorilla-gpu gpu >/dev/null
if ! docker run --rm -v isic224:/vol gorilla-gpu test -f /vol/metadata.csv; then
  docker run --rm -v "$P/data_full:/src:ro" -v "$P/gpu:/gpu:ro" -v isic224:/vol gorilla-gpu python /gpu/prepare_data.py
fi

folds=("$@"); [ ${#folds[@]} -gt 0 ] || folds=(0 1 2 3 4)
mkdir -p runs
for k in "${folds[@]}"; do
  docker run --rm --gpus all --shm-size=8g \
    -v "$P/workspace:/work:ro" -v isic224:/data:ro -v "$P/inputs/annotations:/annot:ro" -v "$P/runs:/runs" \
    -w /work -e PYTHONDONTWRITEBYTECODE=1 gorilla-gpu \
    python ink_ood.py --data_dir /data/flat --metadata /data/metadata.csv --annot_dir /annot/ISIC \
      --train_split "/data/splits/fold${k}_train.txt" --val_split "/data/splits/fold${k}_val.txt" \
      --test_split "/data/splits/fold${k}_val.txt" \
      --seed $((100 + k)) --fold "$k" --epochs 30 --batch_size 128 --accum_steps 2 --checkpoint last \
      --dissimilar_colours black --num_workers 8 --out_csv "/runs/fold${k}/results.csv" \
    2>&1 | tee "runs/fold${k}.log"
done
