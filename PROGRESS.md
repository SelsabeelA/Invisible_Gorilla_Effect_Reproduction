# PROGRESS — read-only audit (2026-11-30)

Repo: "The Invisible Gorilla Effect in OOD Detection" (Anthony et al., CVPR 2026, arXiv 2602.20068) — small-scale reproduction, Part I (ISIC, ink artefacts, red vs black).
Audit was **read-only**; nothing was run or modified. The notebook `reproduce-results.ipynb` was inspected via its **source cells only** — embedded cell outputs were not opened (per instruction).

---

## MY TASKS — master plan checklist (single source of truth; updated after every step)

Deadline: **~14 Dec 2026** (exact date TBC — confirm). Success criterion: AUROC within the paper's 95% CI or within 3 points, AND the red−black gap has the same sign.
Claims under test: **H1** Mahalanobis detects red ink (similar) better than black (dissimilar); **H2** feature-based methods drop more than confidence-based ones; **H3** MVTec (Harshit's, not mine).
Cut order when quota/time is tight: **BP1 → fewer folds → smaller sweeps. Never cut honest documentation.**

| ID | Task | Status | Notes / blockers |
|----|------|--------|------------------|
| #1.3a | Collection 70: chunked download | **in progress** | Chunked mode built + pushed (`5e35227`: `--collection-70-chunks N`, `isic_id` OR-list searches, one ~1.2 GB chunk on disk at a time, resumable per chunk). **Blocked on the DSL probe** (self-substituting probe issued inside CELL DATA). Whole-70 is impossible: 33,126 imgs @ ~18 MP median ≈ **101 GB**. Fallback if the probe fails: Kaggle-hosted ISIC 2020 dataset — verify names/sizes the same day. Phase A must re-run (session wiped before anything was saved); the old multi-cell sequence is **replaced by ONE idempotent CELL DATA** (bootstrap → probe gate → full build incl. chunked 70 → publish → push). |
| #1.3b | `export_folds.py`: 5 folds, dataset_seed 0, per-fold CSVs (`Path, label, split ∈ {train, val, id_test}`) | not started | Run ONLY on the FINAL train/valid CSV. Must replicate `Select_dataset.k_fold_cross_val` exactly (StratifiedKFold k=5, shuffle, random_state=0, over the artefact-free pool). Note: under the authors' pipeline the eval-time ID test set IS the fold's val split — flag to Harshit. **Harshit needs these ASAP.** |
| #1.3c | Commit the derived CSVs by name; README "Getting the data"; notify → Harshit | not started | After #1.3b works: **size-check first** (flag anything > ~20 MB; estimates: train ≈ 2.5–4 MB, valid < 0.1 MB, manifest ≈ 3 MB, 5 fold CSVs ≈ 1.7 MB each), then commit **by name only**: the 5 `data/ISIC/folds/fold_*.csv` + `data/ISIC/train.csv` + `data/ISIC/valid.csv` + `data/ISIC/manifest_full.csv`. **Never images.** README section already added (Kaggle Dataset name is a placeholder until provided). Then tell the user → Harshit message. |
| #2.2/#2.3 | Training config + fold 0 run | not started | AdamW lr 1e-4; `--weight_decay 0.01` explicit (CLI, not the config value); batch 256 (halve on OOM); 30 epochs (documented reduction from 600 → README edit at this step); `--seed 100 --dataset_seed 0`. Time one epoch; report balanced accuracy + AUC on the val fold vs the 80% always-benign baseline; diagnose before scaling. |
| #3.4 | Metrics: AUROC, AURC, FPR@TPR80, gap | not started | AURC = reuse the authors' `analyse_outputs.py`. FPR@TPR80: ONE convention, documented in the README before first use. gap = AUROC(similar) − AUROC(dissimilar). |
| #3.3 | Settings sweep on fold 0 (red + black) | not started | ODIN T{1,10,100}×eps{1,0.1,0.01,0.001,0.0001}; ReAct pct{0.6,0.7,0.8,0.9}; ViM α{0.25,0.5,0.75}×dim{2,5,10,20}; Mahalanobis over several justified ResNet18 layers; KNN k{1,5,20} over a few layers; MCP/SHE/KDE/LOF defaults. Paper picks best setting per artefact by test AUROC. **Gate: time ONE eval run and give a total-hours estimate BEFORE writing sweep_ood.py.** |
| #4.1/#4.3/#4.4 | Folds 1–4 (`--seed 101–104`), evaluate, compare to paper Table 2, verdict on H1/H2 | not started | User reads Table 2 numbers from the PDF. |
| #8 BP2 | Bootstrap 95% CIs over images + Wilcoxon across folds (include GREEN ink) | not started | Needs green-ink images added to the OOD set — small builder extension (~26 imgs); schedule BEFORE BP2, not at it. |
| #8 BP3 | Gap across ALL Mahalanobis layers and KNN k | not started | |
| #8 BP4 | 100-epoch run (one seed) vs 30 epochs | not started | |
| #8 BP1 | Tune settings on colour charts, test on ink | not started | LAST; needs a small colour-chart download; cut FIRST if tight. |
| Hand-off | Parnian (Ext1): same splits, seeds, OOD settings as Part I | not started | |
| #1.3d | Publish the store+CSVs as a Kaggle Dataset (`publish_data.py`) | not started (script written, **UNTESTED**) | Packs `isic_store_224.tar` + key CSVs into a staging dir; `kaggle datasets create`/`version` (create-or-version is automatic); on auth failure keeps the tar and prints manual-upload instructions. |
| #1.3e | Push small artifacts to GitHub straight from Kaggle (`push_artifacts.py`) | not started (script written, **UNTESTED**) | By-name commit list only (train/valid/manifest/report/pairs + `folds/*` + `metadata/*` when present); files > 20 MB excluded and reported; auth = Kaggle Secret `GITHUB_TOKEN` (PAT, repo scope); fallback = `artifacts_to_commit.zip` + local push. **One-time setup: create the PAT, add the secret, attach it to the notebook.** |
| Hand-off | Harshit: fold CSVs + final settings | not started | Fold CSVs due immediately after the #1.3c push. |
| #14 | Repo clean-up: repro README, deviations+patches list, checkpoints via Git LFS or release | not started | Checkpoints NOT in plain git. |

**Threats to the deadline (flagged early):**
1. **GPU quota (~30 h/week) is the binding constraint.** Rough need: 5×(30-epoch folds) + BP4 (100 epochs) + sweep evals ≈ 25–35 GPU h over two weeks — fits only with care: run *evaluations* on CPU sessions (forward passes only), GPU only for training; the fold-0 epoch timing (#2.3) pins the real numbers.
2. **Collection 70 probe**: if the DSL rejects `isic_id` searches there is no isic-cli path (whole = 101 GB) → same-day decision on the Kaggle-hosted ISIC 2020 fallback.
3. **/kaggle/working volatility + the Save & Run workflow**: the user runs Save & Run All and starts a new session per edit — every notebook cell must be standalone and idempotent (CELL DATA design), and long-lived artifacts must live in git (text) + a Kaggle Dataset (image store), never only in a session.
4. 338 `no_label` rows dropped by design — not a threat; optional value breakdown available.

**Session log:**
- 2026-11-30 Phase A (24 collections) ×2: 15,756 ok rows (train 14,649 + valid 769), 338 `no_label` drops, 0 image problems; `verify_resize.py` 32/32 bit-identical through the loader's `Resize((224,224))` prefix.
- 2026-11-30 (later): first attempt at the standalone #1.3a cell failed its own Phase-A sanity check exactly as designed (fresh session, pilot `train.csv` only — 1,017 rows); the earlier session's outputs were gone. Workflow fix shipped: `publish_data.py` + `push_artifacts.py` + one idempotent CELL DATA.

---

## 0. Git state

- Branch `partI-results`, up to date with `origin/partI-results`. HEAD `ef7335b` "main notebook for partI"; parent `1e2ddad` "Part I: small-scale ISIC run (seed 1, 30 epochs), OOD results red vs black ink".
- Only worktree change: `source/External_methods` reported **deleted** by `git status`. It is a git **symlink** (mode `120000`) pointing at the real, present `source/external_methods/` directory; Windows checkouts commonly drop symlinks. **Harmless**: all imports use `source.external_methods` (lowercase, intact). Cosmetic only.

## 1. What exists (verified)

### Data (`data/ISIC/`)
| File | Content |
|---|---|
| `train.csv` | 1,017 rows, **all ISIC-2016** paths (`2016/train|test/ISIC_*.jpg`); 202 malignant / 815 benign; built by the notebook from `isic-cli` collections 74 (2016 train) + 61 (2016 test), 80/20 split `random_state=0`, benign/malignant only |
| `valid.csv` | 350 rows / 349 unique = 255 ID (2016) **+ 95 appended OOD ink images** (prefixes: 2017, 2020, HAM10000, BCN20000, MSK, smaller_datasets, PROVe-AI, UDA). 1 duplicate row (an ink image — see §3.8) |
| `annotations/Training data/training_data.txt` | **EXISTS, 31,582 lines** — the authors' full artefact-free list, but it is **only a list of relative image paths** (`2016/test/ISIC_0011374.jpg`, …). The images still need downloading on Kaggle; collection IDs per source folder are in `download_ISIC_datasets.sh` (breakdown: §7) |
| `annotations/Ink_annotations/` | `red.txt` 25, `black.txt` 887, `green.txt`, `purple.txt`, `ink_annotation.txt` 2,682 (all colours, one path/line) |
| `annotations/Colour_chart/` | full set + `below_10p_coverage/` (Part II material, untouched) |
| `ood_list_red.txt`, `ood_list_black.txt` (repo root) | the notebook's prefix-normalized copies of the red/black ink lists — **verified identical by basename** (25 / 887 lines = 24 / 884 unique images) |

Format notes (verified, step 1): `training_data.txt` and `ink_annotation.txt` are **prefix-free** paths relative to `data/ISIC/`; the four colour lists (red/black/green/purple) carry the authors' local prefix `../../data/ISIC_collection_processed/` and must be normalized before matching. `ink_annotation.txt` = union of the four colour lists (2,485 unique images). **Labels for the full set are not in the repo and the upstream repo ships no train/valid CSVs** — they must be built with `isic metadata download -c <id> -o <file.csv>` (metadata only; `diagnosis_1` = Benign/Malignant, the same convention the 2016 notebook used). Collection IDs per source folder: `download_ISIC_datasets.sh` (39 commands, 38 unique IDs, ID 66 duplicated). `clear_artefacts()` and the ink selectors `np.loadtxt(..., delimiter=',')` resolve **from the repo root** — CWD-relative, works on Kaggle if run from the clone root.

Overlap facts (verified by basename, step 1): train∩clean list = **613**, valid∩clean = **162** → only **775 of the pilot's 1,272 ID images** are on the clean list (the rest are 2016 images the authors' list excludes); clean∩ink = **0** — the clean list excludes every ink image. `valid.csv` ink rows total **100** (row counts): the appended OOD block is rows 255–349 (95 rows: red-ish 23, black-ish 72; row 254 is still `2016/train/…`, row 255 is `2020/train/…`), and **5 ink rows pre-exist inside the ID part** (indices 90/151/245/247 purple, 243 red). The earlier "black 80/887 (75 randomly sampled + 5 pre-existing)" claim did not reproduce in this audit — replaced with the verified counts. `train.csv` also holds **13 ink rows** (purple 5, black 7, black+purple 1); none are on the clean list, so `clear_artefacts` drops them from training.

### Pilot model + registry (`outputs/`)
- `saved_models/model_list.csv`: 2 rows — seed 0 and seed 1; both `ISIC / setting1 / ResNet18 / SGD lr 1e-3 (cf momentum 0.9) / MultiStepLR / batch 16 / k=5 fold 0 / dataset_seed = seed / clear_artefacts`.
- Only **`ResNet18_ISIC-1.pth`** (44.8 MB) exists. The seed-0 row has **no checkpoint** (aborted run) — `--seed 0` evaluation would crash.
- `experiment_outputs/` contains only the authors' `analyse_outputs.py` (AURC etc.); no result artifacts.

### Pilot results
- `ood_results.csv`: 10 methods × {red, black} AUROC + AUCPR (single model, single fold). Red AUROC 0.44–0.64; black 0.23–0.77.
- `results_partI.csv`: target schema (method, artefact, similar/dissimilar, fold) — but **AURC and FPR@TPR80 columns are empty**.
- Mapping used: red→`similar`, black→`dissimilar` (red ink ≈ reddish lesion ROI — matches the paper abstract's framing).
- **ODIN ≡ MCP exactly** in both colours → ODIN ran at defaults (temperature=1, noiseMagnitude=0), i.e. effectively not ODIN.

### Pipeline pieces already in place (committed on this branch)
- `evaluate_OOD_detection_method.py:181` — the notebook's unpack fix (`_, AUROC, AUCPR = ...[0]`) is applied.
- `source/config/ISIC.py` — `num_epochs = 30` (notebook edit; authors' default is 600 in the other configs), `loader_root = 'data/ISIC/'` (trailing-slash fix applied).
- Micro-metrics plumbing: `--save_results True --save_results_micro True --filename X` writes `outputs/experiment_outputs/Micro_metrics_{ID,OOD}_X.txt` (per-image rows: method, image, OOD score, correct, target, predicted); `analyse_outputs.py` reads these and already computes **AURC**.
- `--fold` CLI arg exists and is injected into the split criteria; folds are `StratifiedKFold(k=5, shuffle=True, random_state=dataset_seed)` over the artefact-free pool (`Select_dataset.py::k_fold_cross_val`).
- `--optimiser AdamW` and `--weight_decay` exist (`common_args.py`); `training_utils.get_optimiser_scheduler` supports AdamW.

## 2. What's missing

1. **Full-scale training pool** — the retrain's prerequisite. `training_data.txt` spans 10 top-level sources; step-1 breakdown: the 31,582 clean images map to **25 collections** (IDs in `download_ISIC_datasets.sh`), and **13 of the script's 38 collections are not needed** (63, 65, 66, 67, 73, 77, 97, 163, 176, 215, 217, 251, 293 — including the entire 2018 task-3 set and 2019/train) → skip them on Kaggle. Labels come from `isic metadata download -c <id> -o <file.csv>` per collection (metadata only; `diagnosis_1` = Benign/Malignant). Need CSVs covering **all 31,582** clean images; the pilot's `train.csv` had only 613 of its 1,017 rows on the clean list → after `clear_artefacts` the pilot trained on ~550 images. Table: §7.
2. **5-fold export** — folds are computed on the fly; no fold files exist. Need a script exporting fold membership (per-fold Path lists + class counts) matching `k_fold_cross_val` exactly, so the Kaggle runs are reproducible and verifiable as a partition.
3. **AdamW retrain** (lr 1e-4, wd 0.01) — supported by CLI but never run. Gotchas: the optimiser reads **`--weight_decay` (CLI, default 1e-10)**, *not* the config's `weight_decay = 1e-2`; the config value is dead for the optimiser. **Approved: pass `--weight_decay 0.01` explicitly on the CLI.** Scheduler defaults to MultiStepLR (milestones 25/50/75 % of epochs, γ=0.2) — whether the paper used this for ISIC is unverified.
4. **Method-settings sweep** — all 10 methods ran at CLI defaults only. No sweep grids exist anywhere in the repo; README §5a points to the paper's supplementary (values not yet extracted).
5. **AURC + FPR@TPR80** — **Approved:** AURC reuses the authors' implementation in `analyse_outputs.py` (it already computes AURC from the micro-metrics files); **FPR@TPR80 is implemented nowhere** (searched) → write it once with a single convention and document it in the README (working definition in §4).
6. **5 trained seeds/folds** — eval re-derives the fold split from the model's registry row, so with only fold-0/seed-1 registered, only fold 0 is evaluable.

## 3. What looks broken / suspicious

1. **~64% accuracy < 80% always-benign baseline** — consistent with under-training: ~490–620 clean training images (613 clean-list rows in train.csv; 620 = 775 × 80% if valid.csv's clean ID rows also join the fold pool — pinned down in step 3), 30 epochs, SGD lr 1e-3. Root cause = pilot `train.csv` is a 2016-only subset, not the clean list. This is what the full retrain fixes.
2. **Direction contradicts the paper**: pilot shows black (dissimilar) beating red (similar) for most methods; the paper's headline result is the opposite (e.g. Mahalanobis +31.5 % AUROC for red). With a broken classifier the IGE cannot manifest — treat pilot AUROCs as a smoke test only. Also red has only **n=23 unique** OOD images (24 rows — one red image, ISIC_6577694, is duplicated in valid.csv, §3.8) → AUROC is extremely noisy; the red AUCPRs (0.84–0.93) mostly reflect the tiny positive set, not quality.
3. **Registry accuracy is a stub**: `training.py:205` records `Validation_accuracy=0` *before* training, so `model_list.csv` never stores real accuracy. The "~64 %" figure came from notebook stdout, which I did not open (per instruction) — treat as user-reported.
4. **ODIN no-op** (see §1) — a sweep is required for it to mean anything.
5. **CWD-relative hard-coded annotation paths** in `ISIC_dataloader.py` — run everything from the repo root.
6. **Colour switch is a global-state hack**: the notebook overwrites `Ink_annotations/ink_annotation.txt` with the red-only/black-only list, runs all methods, then restores from `.orig`. The sweep must replicate backup/restore (or add a proper colour argument). Current local `ink_annotation.txt` = 2,682 lines → the restore worked here.
7. **`num_epochs=30` is the pilot value** left in `source/config/ISIC.py`; the retrain must set epochs deliberately (decision needed, §5).
8. **Duplicate row in `valid.csv`**: `smaller_datasets/Melanoma and Nevus Dermoscopy Images with Confirmed Histopathological Diagnosis/ISIC_6577694.jpg` ×2 — verified to be an ink image, so ID folds are unaffected and the OOD selection's `remove_duplicates` handles it; harmless but worth knowing.

## 4. Explicit assumptions / guesses

- **red=similar / black=dissimilar**: from the paper abstract ("red ink (similar to ROI) compared to black ink (dissimilar)"). High confidence, but not yet checked against the paper's tables.
- **FPR@TPR80 definition (working definition — approved to be fixed and documented in the README)**: fraction of ID images flagged as OOD at the threshold where TPR (fraction of OOD images flagged) = 0.80; if TPR never reaches 0.80, use FPR = 1.0. The convention goes into the README before `aggregate_results.py` runs.
- **AURC definition (approved)**: risk–coverage AUC over combined ID+OOD using ID-task correctness, **as implemented in the authors' `analyse_outputs.py`** (no independent re-derivation).
- **Sweep hyperparameter values**: unknown; plan is to extract them from the paper's supplementary before writing the sweep config.
- **"31,582 = ID training pool"**: `training_data.txt` has exactly 31,582 lines and the data README calls it the artefact-free training restriction list; I have not confirmed the paper's exact fold sizes from it.
- **Kaggle env**: assumed 1× GPU, torch preinstalled; `libauc`, `iterative-stratification`, `isic-cli` need pip install (from `requirements.txt`; untested on Kaggle).
- **Notebook's `ink_annotation.txt.orig`** backup existed only on the Kaggle machine; locally the restored file is consistent (2,682 lines).

## 5. Open questions / decisions needed

1. ~~Labels for non-2016 sources~~ **RESOLVED (approved)**: per-collection `isic metadata download -c <id> -o <file.csv>` (metadata only; `diagnosis_1` = Benign/Malignant, the 2016 notebook's convention). Collection IDs are in `download_ISIC_datasets.sh`; the upstream repo ships no train/valid CSVs (confirmed). *Untested*: whether `diagnosis_1` is populated for all 25 needed collections — `build_full_csv.py` will report per-collection label coverage.
2. ~~Epochs for the retrain~~ **DECIDED**: **30 epochs**, documented in the README as a deliberate reduction from the repo default 600 (Kaggle budget).
3. ~~`--dataset_seed`/`--seed` for the folds~~ **DECIDED**: `--dataset_seed 0` for all 5 folds, `--seed 100+fold` (folds 0–4 → seeds 100–104).
4. **Sweep grid + which methods**: keep the grids small; extract settings from the paper's supplementary where available; **time one evaluation run before writing `sweep_ood.py`**.
5. Whether `num_epochs`/scheduler in `source/config/ISIC.py` should be restored to the authors' defaults after the retrain decision.

## 6. Approved plan (2026-11-30) — small steps, stop after each

**Decisions:** ResNet18 · AdamW lr 1e-4 · wd **0.01 passed explicitly** (`--weight_decay 0.01`) · batch **256** (halve to 128 on OOM) · **30 epochs** (documented reduction from the repo default 600) · `--dataset_seed 0` · `--seed 100+fold` (folds 0–4 → seeds 100–104).

1. ✅ **Step 1 (done, offline)** — breakdown of `training_data.txt` + ink lists by source folder / collection ID → **§7**. 25 collections to fetch, 13 skippable.
2. ⬜ **Step 2 — `build_full_csv.py`** (next): metadata-only download for the 25 collections (`isic metadata download -c <id> -o <file.csv>`); build `train.csv` + `valid.csv` covering all clean images; ink images stay OOD-only; optional 224×224 PIL-bilinear pre-resize with unchanged filenames (the pipeline's first transform is `T.Resize((224,224))`, torchvision default interpolation = bilinear — verified in `source/config/ISIC.py`); warn if any collection looks > ~15 GB.
3. ⬜ **Step 3 — `export_folds.py` + timing script**: export the 5 folds as CSVs replicating `StratifiedKFold(k=5, shuffle=True, random_state=dataset_seed)` for the teammate; time one epoch on ~5k images.

## 7. Step 1 results — offline breakdown (2026-11-30, no internet used)

`training_data.txt`: 31,582 lines = 31,582 unique paths (all `.jpg`), but only **31,416 unique basenames** → 166 filenames appear in ≥2 folders (e.g. `ISIC_0000508.jpg` in both `2016/test/` and `UDA/UDA-1/`): the archive re-hosts images across collections. A row-level k-fold split can therefore put the same lesion in a train and a valid fold — matches the authors' pipeline; document, don't fix.

### The 25 collections to fetch (clean images + red/black ink)
| ID | Clean | Red | Black | Folder |
|---|---|---|---|---|
| 60 | 212 | 0 | 24 | 2017/train |
| 61 | 239 | 0 | 1 | 2016/test |
| 62 | 71 | 0 | 0 | 2018/validation (task 1-2) |
| 64 | 750 | 0 | 0 | 2018/test (task 1-2) |
| 69 | 265 | 0 | 17 | 2017/test |
| 70 | 16,656 | 4 | 74 | 2020/train |
| 71 | 40 | 0 | 1 | 2017/validation |
| 74 | 538 | 1 | 7 | 2016/train |
| 75 | 16 | 0 | 0 | smaller_datasets/Consumer AI apps |
| 166 | 127 | 0 | 0 | smaller_datasets/EASY Dermoscopy Expert Agreement Study |
| 175 | 1,132 | 0 | 12 | smaller_datasets/HIBA Skin Lesions |
| 212 | 1,012 | 3 | 15 | HAM10000 |
| 216 | 613 | 0 | 473 | smaller_datasets/Consecutive biopsies for melanoma across year 2020 |
| 218 | 267 | 0 | 170 | PROVe-AI |
| 249 | 6,335 | 1 | 13 | BCN20000 |
| 286 | 2 | 0 | 0 | MSK/MSK-5 |
| 287 | 48 | 1 | 44 | MSK/MSK-4 |
| 288 | 4 | 1 | 18 | MSK/MSK-3 |
| 289 | 633 | 0 | 3 | MSK/MSK-1 |
| 290 | 1,728 | 1 | 3 | MSK/MSK-2 |
| 291 | 24 | 0 | 0 | UDA/UDA-2 |
| 292 | 218 | 0 | 1 | UDA/UDA-1 |
| 294 | 3 | 12 | 1 | smaller_datasets/Melanoma and Nevus Dermoscopy Images with Confirmed Histopathological Diagnosis |
| 328 | 578 | 0 | 5 | smaller_datasets/Repeated Dermoscopic Images of Melanocytic Lesions |
| 383 | 71 | 0 | 2 | smaller_datasets/Longitudinal Images with Various Types for Lesion Viewer Testing |
| **Σ** | **31,582** | **24** | **884** | 25 collections |

- Red/black counts are **unique images**, attributed via the prefix-free `ink_annotation.txt` paths (the colour lists themselves only carry the authors' local prefix `../../data/ISIC_collection_processed/`).
- Green (26) and purple (1,558) ink images also exist, are excluded from the clean list, and are not part of Part I's red/black protocol.
- `download_ISIC_datasets.sh` collections to **skip**: 63 (2018 train task 1-2), 65 (2019 train), 66 (2018 train task 3 — listed twice in the script), 67 (2018 test task 3), 73 (2018 validation task 3), 77, 97, 163, 176, 215, 217, 251, 293 (SONIC). The 2018 task-3 collections (23k+ images) are not needed at all.
- **Size warning (guess — not verifiable offline)**: biggest by clean-list count are 70/2020-train (16,656) and 249/BCN20000 (6,335); the *full* collections are larger than the clean subsets (2020/train holds ≈33k images in total — from memory, unverified). Rough total for the 25 collections: ~15–25 GB of original JPEGs; no single collection is expected to exceed ~15 GB. `build_full_csv.py` will compute per-collection image counts from the metadata and warn at > ~15 GB using a per-image size estimate calibrated on the first download.
4. ⬜ **Gate** — after the timing report: decide full data vs stratified subsample before launching the 5 folds.
5. ⬜ **Then** — small sweep grids; time ONE evaluation run before writing `sweep_ood.py`; `aggregate_results.py` → AUROC, AURC (authors' implementation), FPR@TPR80 (convention documented in the README).

## 8. Pipeline scripts added 2026-12-04 (supersede the `sweep_ood.py` / `aggregate_results.py` / `export_folds.py` plans above)

Run order, each as a standalone Kaggle notebook generated by `make_notebooks.py` into `notebooks/`:
`00_data_build` (once) → `01_part1_fold0` (check the ID metrics!) → `01_part1_fold1..4` + `02_bp4_longer_run` in parallel → `03_aggregate` (or `python aggregate_results.py --inputs <dirs>` locally).

| Script | Role |
|---|---|
| `build_full_csv.py` (extended) | + green ink OOD rows; `--collection-70-max N` (all malignant + seeded benign sample; decided reduction, Note 1); per-id fetch when ≤300 images are missing and as fallback when a chunked OR-search under-delivers |
| `build_chart_set.py` | BP1 only: SONIC colour-chart images (chart_red similar / chart_blue dissimilar — our assumption) → `data/ISIC/test.csv` (never on the clean list, so out of the ID pool) |
| `export_folds.py` | folds via the repo's own `Dataset_selection_methods` (identical to `training.py`), partition check, `folds/ood_sets.csv` |
| `run_fold_training.py` | AdamW 1e-4, wd 0.01 explicit, batch 256 (auto-halve on OOM), 30 epochs via `IGE_EPOCHS`, seed 100+fold, dataset_seed 0; packages checkpoint + registry row |
| `run_ood_eval.py` | one process per fold: ID metrics (accuracy / balanced acc / AUC vs always-benign), then every sweep setting; ALL OOD groups scored in one loader and split by path; saves raw per-image scores (`scores_<tag>.npz`) |
| `aggregate_results.py` | AUROC, AURC (port of `analyse_outputs.calculate_aurc`, tested identical), FPR@TPR80, gap; paper-style vs chart-tuned (BP1) vs default protocols; bootstrap CI over OOD images + exact Wilcoxon over folds (BP2); per-layer / per-k gaps (BP3); 30 vs 100 epochs (BP4); H1/H2 tables |
| `ige_metrics.py`, `ige_lib.py` | numpy-only metrics (FPR@TPR80 convention documented in the module header) and OOD group definitions |

Small patches to the authors' code: `source/config/ISIC.py` reads `IGE_EPOCHS` (default 30); `processing_data_utils.get_dataloader` reads `IGE_NUM_WORKERS` (default unchanged).
Method set (10): confidence-based MCP, ODIN, ReAct, ViM, SHE, GradNorm; feature-based Mahalanobis, KNN, FeatureNorm, GRAM. **MC-Dropout and Deep Ensemble from the proposal are substituted by SHE and GradNorm** (they need extra dropout / ensemble training; the pilot already ran SHE and GradNorm) — mention in the deviations list.
Known statistical limit: with 5 folds the smallest two-sided exact Wilcoxon p is 0.0625 (one-sided 0.031); the aggregator reports both and the bootstrap CI over OOD images is the main BP2 evidence.
