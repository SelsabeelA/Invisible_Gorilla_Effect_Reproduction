# Part II log

Prompts and replies are saved automatically in `transcripts/` (one JSONL file per Claude Code session).
This file holds what the transcripts can't show.

Section and table numbers refer to arXiv 2602.20068v1 (the version the LLM was given), not the CVPR supplementary.

## Run info

| Field | Value |
|---|---|
| Model | Haiku (`claude-haiku-5-5`), as a fresh general-purpose subagent of a host Claude Code session (run 1). We did it in a sandbox, and it was completely fine to do it without any API key. |
| How code was run | only through `sandbox/sx.sh` → `docker exec` in the locked `gorilla-run` container (torch 2.6 CPU) |
| Start / end date | 2026-11-27 / 2026-12-06 (full run) |
| Smoke-test data | `data_sample/`: 254 ISIC 256 px thumbnails (200 from training_data.txt, 24 red ink, 30 black ink) |
| Isolation check passed (line printed at start) | yes, container: "Isolation OK: only api.anthropic.com is reachable"; GitHub blocked, firewall locked for uid 1000 |
| Isolation of the agent itself | not firewalled (host tools); told to read only `inputs/` + `workspace/`, no web tools; transcript audited afterwards (see below) |
| Contamination notes | `prompts/task.md` and `sandbox/RULES.md` were written by Claude in a session that had read the authors' code; they were limited to what the proposal and paper state, plus our output format and the 30-epoch budget. |

## Prompts (run 1)

Full transcript: `transcripts/run1_haiku_subagent.jsonl` (every prompt, reply and tool call).

| # | Prompt | Why |
|---|---|---|
| 1 | Rules + folders (as in `.claude/agents/paper-reproducer.md`) + `prompts/task.md` verbatim | the task |
| 2 | Follow-up 1: add `--dissimilar_colours` (default green,purple,black as in the paper), document it, re-run smoke tests with `black` and the default | our task text said "black = dissimilar"; the paper pools green/purple/black; Part I reports black only, so both are needed. Spec ambiguity on our side, not an LLM bug |
| 3 | Follow-up 2 (2026-12-06): add `--checkpoint {best,last}` and `--accum_steps N`, document, re-run smoke test with `last`, accumulation 2 | Part I finally used the last-epoch checkpoint (not best-validation as agreed), and its validation set is also its ID test set; batch 256 does not fit a 6 GB GPU, so 2 x 128 with accumulation (as planned in the proposal). Protocol alignment, not an LLM bug |

Opus check of follow-up 2: accumulation divides each micro-batch's summed loss by its group's real sample count and steps
every N micro-batches and on the last group, so each update is the mean over 256 images (BatchNorm still sees 128,
documented). `last` saves the final-epoch model. Transcript re-audit: no web, network or outside-folder access (two reads
of its own backgrounded command's output file in the harness temp folder).

## Isolation audit (run 1)

Parsed every tool call in the transcript: model `claude-haiku-5-5`; 28 tool calls; no WebFetch/WebSearch, no curl/wget/pip/git;
reads only `inputs/paper.txt` (never opened the page images); writes only in `workspace/`.
Slips: (a) invoked the `ponytail` skill twice, triggered by the user's global CLAUDE.md, which overrode the "no skills"
rule (coding-style instructions only, no paper or code knowledge); (b) one Bash call ran on the host instead of through
sx.sh; it used container paths that don't exist on the host and failed without reading anything, then was re-run in the container.

## Opus check (run 1)

- Smoke test re-run in the sandbox: identical AUROCs to the LLM's report (deterministic on CPU), 44 s.
- Fixed split files (never tested by the LLM): work with bare IDs, `ISIC_x.jpg` and path forms; argument guards work.
- Methods checked against their definitions: MCP, ODIN (gradient sign and direction correct), ReAct (percentile of ID
  activations + energy), Mahalanobis (class means, tied covariance, min distance), KNN (normalised features, k-th distance).
- Grids match the paper's Tables 5 and 7; ODIN ε grid correctly read as 10^0…10^-4 (text extraction printed 10^0 as "100").
- Follow-up 1 checked on placeholder files for every ink-listed ID: similar = 23 red-only images in both settings; dissimilar =
  2,455 (green+purple+black) vs 878 (black only, a strict subset); `red` is rejected. Transcript re-audited: still clean.
- Output CSV merges with Part I's `results_partI.csv` in `compare_results.py` (5 methods × 2 sets matched); numbers not comparable yet.

## Contamination check (JPlag 6.3, run 1)

LLM code (`ink_ood.py`, `test_metrics.py`) vs the official repo (64 .py files, vendored libraries excluded), Python, min 12 tokens:
**AVG similarity 2.1 %, MAX 21.0 %, longest match 25 tokens, 18 matches.** Every match is a short generic fragment
(argparse, imports, seeding, loops) scattered over unrelated files (KDE, iResNet, CIDER, DDPM, GAIA, common_args).
**No matches** in the authors' implementations of the five scored methods (`mcp.py`, `odin.py`, `mahalanobis.py`, `KNN.py`;
one 12-token match in `ReAct.py` is a tuple assignment in our Dataset class). Conclusion: no sign of reproduction from memory.
For the report, a baseline would make the 21 % MAX interpretable (e.g. JPlag of an unrelated PyTorch OOD repo vs the authors').
Report: `../jplag_report.jplag` (open at jplag.github.io/JPlag) and `../jplag_report/results.csv`.

## Full run (2026-12-06, local RTX 4050 6 GB)

`bash gpu/run_full.sh`: the LLM's `workspace/` mounted read-only and run unchanged on Part I's 5 folds (train / val;
val is also the ID test set, as in Part I). 30 epochs, last-epoch checkpoint, effective batch 256 (2 x 128 with
accumulation), seed 100+fold, dissimilar = black ink. About 29 min per fold, 2 h 23 min in total (01:44 to 04:07), no errors.
Outputs: `runs/fold<k>/` (results, full grid, delta, checkpoint, log) merged into `runs/results_partII.csv` and
`runs/results_partII_grid.csv`.

Data vs Part I: ID test 3,719–3,727 images (166 duplicate IDs counted once) vs 3,729–3,730; OOD red 22 vs 23, black
863 vs 824 (the LLM's single-colour filter on the annotation lists vs Part I's own sets). No OOD image is in any
training fold (checked). ID accuracy at the final epoch: 0.804–0.817 (Part I: 0.745–0.771).

AUROC, mean (sd) over 5 folds. Command: `python compare_results.py data_full/partI/results_partI.csv runs/results_partII.csv`

| Method | Red (similar), Part I | Part II | diff pp | Black (dissimilar), Part I | Part II | diff pp |
|---|---|---|---|---|---|---|
| MCP | 0.543 (0.051) | 0.600 (0.030) | +5.7 | 0.632 (0.012) | 0.662 (0.034) | +3.0 |
| ODIN | 0.575 (0.074) | 0.644 (0.019) | +6.9 | 0.632 (0.012) | 0.661 (0.035) | +2.9 |
| ReAct | 0.583 (0.069) | 0.549 (0.061) | -3.4 | 0.622 (0.108) | 0.618 (0.055) | -0.5 |
| Mahalanobis | 0.765 (0.027) | 0.721 (0.030) | -4.5 | 0.444 (0.039) | 0.388 (0.028) | -5.6 |
| KNN | 0.819 (0.023) | 0.819 (0.018) | +0.1 | 0.484 (0.011) | 0.569 (0.019) | +8.5 |

3 of 10 AUROCs within ±3 pp of Part I (ODIN black, ReAct black, KNN red); the others differ by 3.0–8.5 pp.

Gap Δ = AUROC(red) − AUROC(black) in pp, mean (sd) over folds; relative gap = AUROC(red)/AUROC(black) − 1;
one-sided Wilcoxon over 5 folds (smallest possible p = 0.031):

| Method | Part I Δ | Part II Δ | Part II relative | Part II folds with Δ > 0 | Part II p |
|---|---|---|---|---|---|
| MCP | -8.9 (5.8) | -6.2 (1.8) | -9.4 % | 0/5 | 1.000 |
| ODIN | -5.6 (7.8) | -1.7 (3.3) | -2.5 % | 1/5 | 0.844 |
| ReAct | -3.9 (15.1) | -6.9 (6.5) | -11.2 % | 1/5 | 0.969 |
| Mahalanobis | +32.1 (5.0) | +33.3 (2.8) | +85.8 % | 5/5 | 0.031 |
| KNN | +33.4 (2.1) | +25.0 (1.4) | +44.0 % | 5/5 | 0.031 |

Δ has the same sign in both parts for 5/5 methods (Part I's folds with Δ > 0: 0, 1, 1, 5, 5, the same counts).
Family means: feature-based +29.2 pp (Part I +32.8), confidence-based -4.9 pp (Part I -6.1).

**Conclusion.** The LLM's code reproduces the paper's qualitative finding: the feature-based detectors (Mahalanobis,
KNN) find red ink, which is similar in colour to the lesions, far more easily than black ink, in every fold; the
confidence-based scores show no such advantage. Absolute AUROCs differ by up to 8.5 pp. Likely causes:
(1) layer search: the LLM searches Mahalanobis over 8 block outputs and KNN only at the penultimate layer, while
the authors' code searches every module (it picks layer4.0.conv1 / fc for Mahalanobis and layer2.0.bn1 / layer4.0.bn1
for KNN); this fits the KNN-black and Mahalanobis differences; (2) different training pipelines (the LLM's model
reaches higher ID accuracy); (3) the red set is tiny (22–23 images), so one image moves AUROC by up to 1/22 ≈ 4.5 pp
and the fold sd on red is 2–7 pp.

Only AUROC is comparable. AURC uses different definitions (Part II ≈ 0.004 on red, Part I ≈ 0.12). FPR@TPR80 uses
opposite positive classes: Part II's FPR is the share of OOD images accepted at 80 % ID recall (e.g. 14/22), Part I's
is the share of ID images at 80 % OOD recall (e.g. 2376/3730).

Clean-up before commit (2026-12-06): deleted the smoke-test checkpoints (`workspace/smoke*/*.pt`) and
`workspace/__pycache__`. No code in `workspace/` was touched.

## Manual fixes

Every change a human makes to `workspace/`, including one-line ones. A fix the LLM makes because we pointed at an error counts as a follow-up prompt, not a manual fix: note it here with "prompted".

| # | Date | File | What broke | Fix | Manual / prompted | Lines changed |
|---|---|---|---|---|---|---|
| 1 | | | | | | |

## Paper gaps

Details the paper leaves out. Copy the LLM's entries from `workspace/NOTES.md` and add your own.

| # | Missing detail | Where we looked | LLM's choice | Part I's (code) value | Effect on results? |
|---|---|---|---|---|---|
| 1 | H1's "31.5% higher AUROC": relative or percentage points? | | | | both reported in the full-run gap table |
| 2 | Supplementary says 600 optimisation steps, but milestones 150/300/450 read as epochs (BP4) | supp Sec 8 | 30-epoch budget, milestones scaled to 8/15/22 | | |
| 3 | No validation split described, yet best-validation checkpoint needed | Sec 3.1, supp Sec 8 | 10% of the training part, stratified | | |
| 4 | LR decay factor | supp Sec 8 | gamma 0.1 | | |
| 5 | Probability of the perspective augmentation | supp Sec 8 | 0.5 | | |
| 6 | Indeterminate diagnoses | Sec 3.1 | dropped | | |
| 7 | Images with several ink colours | Sec 3.1, supp Tables 9–13 | dropped (single-colour only) | | |
| 8 | Which score ReAct uses | supp Sec 9 | energy (original ReAct paper) | | |
| 9 | Mahalanobis "66 ResNet18 layer settings": which modules | supp Table 5, Fig. 6 | 8 residual-block outputs only (simplified) | every module (picks layer4.0.conv1 red, fc black) | likely part of the 4–6 pp Mahalanobis difference |
| 10 | KNN layer search | supp Table 5 | penultimate layer only (simplified) | every module, k = 1 (picks layer2.0.bn1 red, layer4.0.bn1 black) | KNN black 8.5 pp higher in Part II |
| 11 | AURC is named but not defined | supp Sec 14 | mean OOD fraction over coverage (most ID-like first) | another definition (≈ 0.12 vs ≈ 0.004 on red) | not comparable; compare AUROC only |
| 12 | Hyperparameter selection uses the OOD test set (paper's protocol) | supp Sec 9, Table 2 caption | followed, per fold; full grid saved in `*_grid` for BP1 | same protocol in Part I's final results | optimistic AUROCs in both parts; like-for-like |
| 13 | FPR@TPR80: which class is positive | supp Sec 14 | ID positive (FPR over OOD images) | OOD positive (FPR over ID images) | not comparable |
| 14 | ODIN ε = 0 in the grid | supp Table 7 | not in grid (10^0…10^-4, as the table lists) | grid includes 0 (picked for black) | small, ODIN black within 3 pp |
