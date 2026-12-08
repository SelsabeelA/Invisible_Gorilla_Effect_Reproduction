# NOTES: what the paper leaves open, and what was chosen

Scope: ISIC ink benchmark only (ResNet18, benign vs malignant, five OOD scores). Colour charts, MVTec, CheXpert, VGG16/ViT, the colour-jitter and subspace mitigations, and the 40-method study are out of scope.

Where the paper was read: main text Sec 3.1 (datasets), Sec 3.2 (methods), Table 1 (split sizes), Sec 4.2 and Table 2 (ISIC results); supplementary Sec 7 (hardware), Sec 8 (training), Sec 9 (hyperparameters, Tables 5 and 7), Sec 10 and Tables 9 to 13 (ink annotation counts), Sec 12 (similarity definition), Sec 14 (AURC and FPR@TPR80 definitions).

## Data and splits

| Detail | Paper | Choice here |
|---|---|---|
| ID training pool | "planar images with no rulers, ink or colour charts", 25,266 train + 6,316 ID test (Table 1) | `annotations/ISIC/Training data/training_data.txt` (31,582 lines). Duplicates by ID are removed, giving 31,416 unique IDs, because the paper says duplicates were removed (Sec 8). Any ID in the ink or colour-chart lists is also excluded (none overlap in the lists). The per-split counts will therefore differ slightly from Table 1. |
| CV | "five repetitions of five-fold cross-validation" (Sec 8) | `StratifiedKFold(5, shuffle=True, random_state=seed)`. `--fold` picks the held-out ID test fold (about 6.3k images in the full run). `--seed` controls the shuffle and the weight init. Paper's "25 seeds" = 5 seeds x 5 folds here. |
| Validation set | Not mentioned, yet "best validation accuracy" is required | 10% of the non-test part of the fold, stratified, `random_state=seed`. Never used for OOD scoring. |
| Labels | "malignant or benign" | `diagnosis_1` in metadata: Benign=0, Malignant=1. `Indeterminate` rows are dropped (not stated in paper). |
| ISIC ink OOD, similar | Red ink (Sec 4.2, Table 2 caption) | Images whose only ink colour is red (`Ink_annotations/red.txt`). |
| ISIC ink OOD, dissimilar | Green, purple, black ink | Default `--dissimilar_colours green,purple,black`: images whose only ink colour is green, purple or black. Option `--dissimilar_colours black` gives black-only images (the task text's "black ink = dissimilar"). Both settings are for the study; the paper default is green,purple,black. |
| Multi-colour ink images | Not stated for ISIC; MVTec excludes them (Sec 3.1); Table 13 counts single-colour images | Excluded: an image listed under two or more ink colours is dropped. The rule is applied over all four ink colours regardless of `--dissimilar_colours`. |
| Similarity threshold | Euclidean RGB threshold per benchmark, SAM masks (Sec 3.1, Sec 12) | Not recomputed. The authors' colour lists already encode similar (red) vs dissimilar (green, purple, black), so the lists are used directly. The SAM-based RGB values for ISIC ink are not given in the paper, and the SAM weights are not available offline. Only the ISIC colour-chart table (Table 16, threshold 90) is in the paper. |
| Image pipeline | Resize to 224x224, then centre-crop; per-channel mean/std from the training set (Sec 8, Sec 3.1) | `Resize((224,224))` bilinear, then ToTensor. Mean and std are computed over the ID training split with the same resize. The centre-crop is a no-op after the resize. |
| Train augmentation | Rotation up to 45 deg, random crop with up to 25 px padding, horizontal flip p=0.5, perspective distortion 0.2; no colour augmentation (Sec 8) | `RandomRotation(45)`, `RandomCrop(224, padding=25)`, `RandomHorizontalFlip(0.5)`, `RandomPerspective(0.2, p=0.5)`. The paper does not give the perspective probability; 0.5 is used. |
| Eval features | Not stated | Non-augmented training images, eval mode. Used for ReAct, Mahalanobis and KNN fitting, and for every test-time score. |

## Model and training

| Detail | Paper | Choice here |
|---|---|---|
| Architecture | ResNet18 | `torchvision.models.resnet18(weights=None, num_classes=2)`. Trained from scratch, with He (Kaiming) init as Sec 8 says. Pretrained weights are not used (the paper says He init; no offline weights exist anyway). |
| Optimiser | AdamW, lr 1e-4, weight decay 0.01 | As stated. |
| Epochs | "600 optimisation steps" (Sec 8) but milestones at epochs 150, 300, 450 | Shared budget: at most 30 epochs. The milestones are scaled by 30/600: `round(30*m/600)` for m in (150, 300, 450), so 8, 15 and 22. This is a choice, and the paper's 600 is inconsistent with its own epoch milestones. |
| LR decay factor | Not stated | `gamma=0.1` (PyTorch `MultiStepLR` default). |
| Batch size | 256 (Sec 8) | 256 default, `--batch_size`. |
| Gradient accumulation | Not in paper; needed to fit 256 on a 6 GB GPU | `--accum_steps N` (default 1). Each optimiser update is the mean loss over N micro-batches of `--batch_size`, i.e. one batch of batch_size x N samples (paper's 256 = 128 x 2). Per-sample losses are summed and divided by the group's real sample count, so the smaller last group of an epoch is weighted correctly and still stepped (not dropped). Caveat: BatchNorm statistics are computed per micro-batch of 128, not over 256, so training is not bit-identical to a single batch of 256. |
| Checkpoint choice | Shared budget: keep the best validation accuracy | `--checkpoint best` (default) keeps the best-validation epoch. `--checkpoint last` uses the model after the final epoch and does not select on validation; validation accuracy is still printed each epoch. The study runs `last`. |
| Loss | Cross-entropy (Sec 8) | `nn.CrossEntropyLoss`. |
| Checkpoint | Shared budget: keep the best validation accuracy | Saved at each epoch that improves validation accuracy (`best_seed{seed}_fold{fold}.pt`), reloaded at the end. |
| Determinism | cuDNN deterministic (supp Sec 7) | `torch.backends.cudnn.deterministic = True`, seeds set for `random`, `numpy` and `torch`. |
| Device | CUDA GPU in the paper (RTX A5000) | Automatic: CUDA if available, else CPU. |

## OOD scores

Every hyperparameter grid comes from the paper's supplementary tables (Tables 5 and 7). The grid is searched for each method, and the setting with the best AUROC for each artefact (similar, dissimilar) is reported for each fold. This follows the paper's rule (Sec 9: "for each OOD artefact type, we selected the hyperparameter setting that achieved the highest mean performance for that specific artefact"). The paper averages over seeds; here each fold is one model, so the selection is per fold. **This selection uses the OOD test set itself, so the reported numbers are optimistic.** It matches the paper's protocol, but no held-out OOD data exists to select on. The full grid is in `results.csv_grid` (with a `selected` flag), so any other selection rule can be applied afterwards.

- **MCP**: maximum softmax probability at T=1. No hyperparameters.
- **ODIN**: temperature T in {1, 10, 100} and perturbation magnitude eps in {1, 0.1, 0.01, 0.001, 0.0001} (15 settings). The paper prints eps=10^0 as "100". The perturbation is applied to the normalised input, `x' = x - eps*sign(grad of -log softmax_yhat(x)/T)`. No per-channel std rescaling as in the ODIN code, because the paper does not mention it. Score = max softmax of `logits(x')/T`.
- **ReAct**: clip threshold c at the p-th percentile of the penultimate activations over the ID training split, p in {0.6, 0.7, 0.8, 0.9} (4 settings). The paper does not say which score is used; the original ReAct paper uses the energy score. Score = `logsumexp(fc(min(h, c)))` (higher = more ID). Upper-only clipping, since the features are post-ReLU.
- **Mahalanobis**: class-conditional Gaussians with true training labels and a tied covariance, fitted on the ID training split. Features are the global-average-pooled outputs of one residual block; 8 settings (layer1.0 to layer4.1). Score = minus the minimum Mahalanobis distance over the two classes. The paper's Table 5 lists 66 ResNet18 "layer" settings, which includes intermediate modules; only the 8 residual-block outputs are used here (simplification). No input-preprocessing noise is applied (the paper does not list one for this method).
- **KNN** (deep kNN, Sun et al.): penultimate features L2-normalised; the bank is the ID training split; score = minus the distance to the k-th nearest neighbour. k in {1, 3, 5, 10, 20} (paper's grid). Only the penultimate layer is used; the paper's Table 5 also searches layers. In the smoke run the bank has only 16 items, so k values above the bank size are skipped; in the full run all k values are used.

Selected settings are recorded per fold in `results.csv_grid`.

## Metrics

- **AUROC**: `sklearn.metrics.roc_auc_score`, ID as positive, higher score = more ID.
- **FPR@TPR80**: the fraction of OOD accepted when 80% of ID is accepted, from `roc_curve` (paper Sec 14 gives the metric name, not the formula).
- **AURC**: the paper names it (Sec 14) but does not define it. The definition here: sort samples by score, most ID-like first; at each prefix the "risk" is the fraction of OOD samples in the prefix; AURC is the mean of this risk over all prefixes. Lower is better, range [0,1]. This is a choice; a different normalisation would change the numbers.
- **Delta**: `AUROC(similar) - AUROC(dissimilar)`, using the selected setting for each artefact (written to `results.csv_delta`).

## Smoke-test caveats

- The sandbox `/data` holds only 254 ISIC images (200 of them in the training list, with labels). The smoke run caps each set at 16 images, one epoch. Its AUROCs are noise from an untrained model; they show that the code runs, not the results.
- A second run without `--limit` (fold 2, seed 1, 1 epoch) checked the split path: 143 train, 16 val, 40 ID test, 23 similar and 30 dissimilar ink images, all from the sample.
- The metric self-check (`test_metrics.py`) checks perfect and reversed detection cases and the AURC formula for one case.

## Not reproduced / open

- Full ISIC metadata and images are not in the sandbox; the full run needs `/data/metadata.csv` covering the full training list.
- Paper's exact ink counts (2,358 ink images) will not match the counts from the annotation lists here; the lists contain 2,485 unique IDs over all ink colours, before the multi-colour exclusion.
- Mahalanobis layer grid and KNN layer grid are simplified (see above).
- No statistics across seeds are computed; the CSV holds one row per run and the summary is left to the reader.
- Runtime on a GPU is not measured; the ODIN grid needs 15 extra forward and backward passes per image set.
