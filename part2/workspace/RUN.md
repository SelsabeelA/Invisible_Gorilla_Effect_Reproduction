# Running the ISIC ink OOD benchmark

Files: `ink_ood.py` (pipeline, training, five OOD scores, evaluation), `test_metrics.py` (metric self-check).
Inside the sandbox the code lives in `/work`; on the GPU machine use the same paths with your own data locations.

## Self-check and smoke test (CPU, tiny subset, 1 epoch)

```
cd /work && python3 test_metrics.py && python3 ink_ood.py --data_dir /data --metadata /data/metadata.csv --annot_dir /paper/annotations/ISIC --epochs 1 --batch_size 16 --limit 16 --fold 0 --seed 0 --num_workers 0 --out_csv /work/smoke/results.csv
```

Host wrapper used here:
`bash "E:/HARSHIT PODDAR/University/KTH 2025/class/Y 2/P2/deep learning adv/final project/part2/sandbox/sx.sh" "<command above>"`

## Full run (GPU; device is picked automatically)

One run = one seed (split shuffle + weight init) and one test fold. The paper's 25 models are 5 seeds x 5 folds.

```
for SEED in 0 1 2 3 4; do
  for FOLD in 0 1 2 3 4; do
    python3 ink_ood.py --data_dir /data --metadata /data/metadata.csv \
      --annot_dir /paper/annotations/ISIC \
      --seed $SEED --fold $FOLD --epochs 30 --batch_size 256 --num_workers 8 \
      --out_csv /work/runs/seed${SEED}_fold${FOLD}/results.csv
  done
done
```

Merge the per-run results into one CSV (header once):

```
OUT=/work/runs/results_all.csv
first=1
for f in /work/runs/seed*_fold*/results.csv; do
  if [ $first -eq 1 ]; then cat "$f" > "$OUT"; first=0; else tail -n +2 "$f" >> "$OUT"; fi
done
```

Per-run side files: `results.csv_grid` (every hyperparameter setting, `selected` flag) and `results.csv_delta` (AUROC similar minus dissimilar).

## Checkpoint choice and gradient accumulation

- `--checkpoint best` (default): keep the epoch with the best validation accuracy.
- `--checkpoint last`: use the model after the final epoch. Validation accuracy is still printed each epoch but does not select the model.
- `--accum_steps N` (default 1): gradient accumulation. `--batch_size` is the per-step micro-batch, and each optimiser update uses N micro-batches, i.e. batch_size x N samples. For the paper's batch of 256 on a 6 GB GPU: `--batch_size 128 --accum_steps 2`. The last, smaller group of an epoch is stepped too (nothing is dropped). The loss is summed per sample and divided by the group's real sample count, so each update is the mean over one batch of batch_size x N.

Full run with the paper-equivalent batch on a 6 GB GPU, last-epoch model, black-only dissimilar set:

```
for SEED in 0 1 2 3 4; do
  for FOLD in 0 1 2 3 4; do
    python3 ink_ood.py --data_dir /data --metadata /data/metadata.csv \
      --annot_dir /paper/annotations/ISIC \
      --seed $SEED --fold $FOLD --epochs 30 --batch_size 128 --accum_steps 2 \
      --checkpoint last --dissimilar_colours black --num_workers 8 \
      --out_csv /work/runs_black_last/seed${SEED}_fold${FOLD}/results.csv
  done
done
```

Checkpoint files are named `<best|last>_seed<S>_fold<F>.pt` in the output folder.

## Dissimilar ink colours

`--dissimilar_colours` takes a comma-separated subset of `green,purple,black`.
- Default `green,purple,black`: the paper's dissimilar set.
- `--dissimilar_colours black`: black-only dissimilar set, as in the task text.
The single-colour rule is always applied over all four ink colours, so an image with red plus black ink is dropped in both settings. Red is always the similar set and cannot be passed here.

Black-only full run: add `--dissimilar_colours black` to each command above and write to a separate output tree, e.g. `/work/runs_black/...`.

## Fixed split files (optional)

Give all three, one image ID per line (bare `ISIC_xxx`, `ISIC_xxx.jpg` or a path all work):

```
python3 ink_ood.py --data_dir /data --metadata /data/metadata.csv --annot_dir /paper/annotations/ISIC \
  --train_split train.txt --val_split val.txt --test_split test.txt \
  --epochs 30 --out_csv /work/runs/fixed/results.csv
```

When split files are given, `--seed` and `--fold` only affect model initialisation and the sampling of `--limit`.

## Output columns

`method,artefact,similar/dissimilar,fold,AUROC,AURC,FPR@TPR80`, one row per method x {similar, dissimilar} per run.
Method names: MCP, ODIN, ReAct, Mahalanobis, KNN. Artefact is always `ink`. AUROC and AURC are in [0,1].
