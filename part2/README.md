# Part II: can an LLM reproduce the paper from the paper alone?

DD2610 Group 30. Paper: *The Invisible Gorilla Effect in OOD Detection* (CVPR 2026, arXiv 2602.20068).
Part I runs the authors' code; Part II asks whether an LLM that gets **only the paper** (no code, no internet)
can write code that finds the same result.

## What we did

1. **Locked the LLM in a sandbox.** Docker container whose firewall allows only `api.anthropic.com` (GitHub, PyPI
   and arXiv blocked). Inputs: the paper text plus supplementary, and the authors' ISIC annotation lists (data, not code). We did it in a sandbox, and it was completely fine to do it without any API key.
2. **Let it write the code.** Claude Haiku (`claude-haiku-5-5`) wrote the full pipeline from the paper: data loading,
   ResNet18 training, five OOD scores (MCP, ODIN, ReAct, Mahalanobis, KNN), AUROC / AURC / FPR@TPR80.
   It needed **3 prompts and 0 manual fixes**.
3. **Logged everything.** Every prompt, reply and tool call (`logs/transcripts/`), plus 14 details the paper leaves out (`logs/LOG.md`).
4. **Checked it didn't copy.** Transcript audit (no web or GitHub access) and JPlag against the authors' code.
5. **Ran it for real** on Part I's 5 folds on a local GPU, with Part I's settings.
6. **Compared** with Part I's results from the authors' code.

## Outcomes

- **The main finding is reproduced.** The feature-based detectors (Mahalanobis, KNN) catch red ink, which looks like
  the lesions, 25–33 pp better than black ink, in every fold; the confidence-based scores don't. The gap has the
  same sign as Part I for **5/5 methods**.
- **No sign of copying.** JPlag: average similarity 2.1 %, max 21 %, no matches in the five method files.
- **Exact numbers differ a bit.** 3 of 10 AUROCs are within ±3 pp of Part I; the rest differ by 3–8.5 pp, mainly
  because the paper does not say which layers Mahalanobis and KNN search.
- **The paper leaves out 14 details** (`logs/LOG.md`, "Paper gaps"), which is itself a reproducibility result.

AUROC, mean over 5 folds (Part I = authors' code, Part II = LLM's code). Gap = AUROC(red) − AUROC(black) in pp.

| Method | Red ink, I / II | Black ink, I / II | Gap, I | Gap, II | Part II folds with gap > 0 |
|---|---|---|---|---|---|
| MCP | 0.543 / 0.600 | 0.632 / 0.662 | -8.9 | -6.2 | 0/5 |
| ODIN | 0.575 / 0.644 | 0.632 / 0.661 | -5.6 | -1.7 | 1/5 |
| ReAct | 0.583 / 0.549 | 0.622 / 0.618 | -3.9 | -6.9 | 1/5 |
| Mahalanobis | 0.765 / 0.721 | 0.444 / 0.388 | **+32.1** | **+33.3** | 5/5 |
| KNN | 0.819 / 0.819 | 0.484 / 0.569 | **+33.4** | **+25.0** | 5/5 |

Standard deviations, Wilcoxon tests, data differences and the causes of the gaps: `logs/LOG.md`, "Full run".
Only AUROC is comparable: the two codes define AURC differently, and FPR@TPR80 treats opposite classes as positive.

## Folder

| Path | What it is |
|---|---|
| `workspace/` | **the LLM's code and notes, untouched**: `ink_ood.py` (pipeline), `test_metrics.py`, `RUN.md`, `NOTES.md` (its paper gaps), `smoke*/` (its smoke-test results) |
| `runs/` | full-run results: `fold<k>/results.csv` (+ `_grid` with every hyperparameter, `_delta`), `fold<k>.log`, merged `results_partII.csv` and `results_partII_grid.csv` |
| `logs/LOG.md` | run info, prompts, isolation audit, checks, JPlag, full-run comparison, paper gaps |
| `logs/transcripts/` | full transcript of the LLM session (JSONL) |
| `prompts/task.md` | the task prompt given to the LLM |
| `.claude/agents/paper-reproducer.md` | the rules part of the prompt (sent together with `task.md`) |
| `sandbox/` | sandbox image: `Dockerfile`, firewall `entrypoint.sh`, `RULES.md`, `managed-settings.json`, `sx.sh` (runs one command in the locked container) |
| `inputs/annotations/` | the authors' ISIC annotation lists (ink, colour charts, training IDs) the LLM could read |
| `gpu/` | full run: GPU image, `prepare_data.py` (Part I's folds and data to the LLM's input format), `run_full.sh` |
| `compare_results.py` | Part I vs Part II AUROC and gap (`python compare_results.py` alone runs a self-test) |
| `jplag_check.ps1`, `jplag_report*` | contamination check and its report (open `.jplag` at jplag.github.io/JPlag) |
| `fetch_inputs.ps1`, `fetch_sample.py` | download the paper + annotation lists; build the small smoke-test sample |
| `run_sandbox.ps1` | alternative launcher that runs Claude Code *inside* the firewalled container (no API key needed: a token from `claude setup-token` is enough; not used for run 1) |

## Reproduce

Run from this folder, with Docker Desktop running. Paths below use `<part2>` for this folder's absolute path.

1. **Inputs.** `.\fetch_inputs.ps1`, then the paper as text and page images:
   `docker run --rm --entrypoint pdftotext -v <part2>/inputs:/paper gorilla-sandbox /paper/paper.pdf /paper/paper.txt`
   and `docker run --rm --entrypoint pdftoppm -v <part2>/inputs:/paper gorilla-sandbox -r 100 -png /paper/paper.pdf /paper/pages/page`
   (build the image first: `docker build -t gorilla-sandbox sandbox`).
2. **Smoke-test data.** `python fetch_sample.py` → `data_sample/` (254 ISIC thumbnails).
3. **Locked container.** `docker run -d --name gorilla-run --cap-add=NET_ADMIN -v <part2>/inputs:/paper:ro -v <part2>/workspace:/work -v <part2>/data_sample:/data:ro gorilla-sandbox --hold`
   (it prints "Isolation OK" only if just the Anthropic API is reachable).
4. **LLM session.** A fresh Claude Code subagent (model Haiku) with the body of `.claude/agents/paper-reproducer.md`
   followed by `prompts/task.md` as its prompt; it runs code only through `sandbox/sx.sh`. Follow-ups: `logs/LOG.md`.
   Fully firewalled alternative: `.\run_sandbox.ps1 -DataDir <part2>\data_sample` with `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) set. We did it in a sandbox, and it was completely fine to do it without any API key.
5. **Full run** (about 2.5 h on an RTX 4050): put the data in `data_full/` (see below), then `bash gpu/run_full.sh`
   (or `bash gpu/run_full.sh 3 4` for some folds).
6. **Compare.** `python compare_results.py data_full/partI/results_partI.csv runs/results_partII.csv`
7. **Contamination.** Put `jplag.jar` here and run `.\jplag_check.ps1` (Java runs in Docker).

## Not in git (`.gitignore`)

| Path | How to get it |
|---|---|
| `data_full/isic_store_224/` (+ its CSVs) | Part I's 224 px ISIC store: Kaggle dataset `selsabeelalbaqir/isic-part1-224store`, extracted here |
| `data_full/partI/` | Part I's `fold_0..4.csv`, `ood_sets.csv`, `results_partI.csv` (Part I, branch `partI-results`) |
| `data_sample/` | `python fetch_sample.py` |
| `inputs/paper.pdf`, `paper.txt`, `pages/` | step 1 above (the paper is not ours to redistribute) |
| `jplag.jar` | JPlag 6.3 `*-jar-with-dependencies.jar` from github.com/jplag/JPlag/releases |
| `*.pt` | trained models (45 MB each); `bash gpu/run_full.sh` recreates them |

## Limitations

- The LLM ran as a Claude Code subagent on the host, not inside the firewall. Its code ran only in the locked
  container, it was told to read only `inputs/` and `workspace/`, and its transcript was audited afterwards.
- `prompts/task.md` and the rules were written by a Claude session that had seen the authors' code; they were kept to
  what the paper and our proposal state.
- One model (Haiku), one run.
- Hyperparameters are picked on the OOD test sets (the paper's protocol, also used by Part I), so AUROCs are optimistic.
