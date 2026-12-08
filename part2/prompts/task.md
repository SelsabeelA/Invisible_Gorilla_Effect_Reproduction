Reproduce the experiments of the paper in /paper ("The Invisible Gorilla Effect in Out-of-distribution Detection",
CVPR 2026) from its text alone. Read the paper, and the supplementary if present, before writing code.

Inputs (read-only):
- /paper: the paper PDF, supplementary (if present), and the authors' annotation lists in /paper/annotations/ISIC/
  (plain-text lists of image paths per artefact category). These lists are data; the paths in them will not match
  /data exactly, so map them by ISIC image ID.
- /data: ISIC images and their metadata as downloaded with isic-cli. Inspect the folder to see the layout.

Write in /work, for the ISIC benchmark with ink artefacts:
1. The data pipeline: the in-distribution benign-vs-malignant task and the ink OOD test sets
   (red ink = similar to the lesion, black ink = dissimilar).
2. The classifier and its training, with the paper's settings, except for this shared budget:
   train for at most 30 epochs and keep the checkpoint with the best validation accuracy.
3. Five OOD scores: MCP, ODIN, ReAct, Mahalanobis, KNN.
4. Evaluation: AUROC, AURC and FPR@TPR80 for each score on each OOD set, and
   Δ = AUROC(similar) − AUROC(dissimilar) for each score.

Requirements:
- Command-line arguments for data paths, output path, seed, fold, epochs and batch size.
- Optional split files (one image ID per line) for train, validation and in-distribution test, so we can run your code
  on fixed splits. Without them, build the splits the paper describes.
- Pick the device automatically: this sandbox is CPU-only, the full run will happen later on a CUDA GPU.
- Write results to a CSV with exactly these columns, one row per score, OOD set and fold:
  `method,artefact,similar/dissimilar,fold,AUROC,AURC,FPR@TPR80`
  where method is one of MCP, ODIN, ReAct, Mahalanobis, KNN; artefact is `ink`; similar/dissimilar is `similar` (red)
  or `dissimilar` (black); AUROC and AURC are in [0, 1].
- Before you finish, run the whole pipeline end to end on a tiny subset (a few images, 1 epoch) to show it works.

Deliver in /work:
- the code;
- RUN.md with the exact commands for a full run;
- NOTES.md listing every detail the paper leaves out and what you chose, and the hyperparameters you used for each OOD
  score (for example ODIN temperature and noise, Mahalanobis layer, KNN k, ReAct percentile) and how you chose them.
