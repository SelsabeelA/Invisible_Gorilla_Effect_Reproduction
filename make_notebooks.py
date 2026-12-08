#!/usr/bin/env python
"""make_notebooks.py -- (re)generate the standalone Kaggle notebooks in notebooks/.

Every notebook is thin: it clones the repo branch, restores the ISIC store from the attached Kaggle
Dataset, and calls one repo script. All logic lives in the scripts (versioned, testable). Edit the
settings at the top of a notebook, then 'Save & Run All (Commit)'.

    python make_notebooks.py          # writes notebooks/*.ipynb
"""
import json
from pathlib import Path

REPO = 'https://github.com/SelsabeelA/Invisible_Gorilla_Effect_Reproduction.git'
BRANCH = 'partI-results'


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.strip('\n').splitlines(True)}


def notebook(cells):
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                                        'name': 'python3'},
                                         'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 5}


SETUP = f"""
import os
os.makedirs('/kaggle/temp', exist_ok=True)
%cd /kaggle/temp
!rm -rf repo && git clone -q -b {BRANCH} {REPO} repo
%cd repo
!pip install -q -r requirements.txt {{EXTRA_PIP}}
"""

RESTORE = """
# restore the 224px ISIC image store + CSVs from the attached Kaggle Dataset (Add Input -> your dataset);
# works whether Kaggle shows the dataset as a .tar or as an already-unpacked folder
!python restore_store.py
"""

RESTORE_OPTIONAL = """
# resume from a previous dataset version if one is attached (otherwise build from scratch)
!python restore_store.py --optional
"""

TOKEN = """
# GitHub PAT (repo scope) from the Kaggle secret; the secret must be attached to this notebook (Add-ons -> Secrets)
try:
    from kaggle_secrets import UserSecretsClient
    _c = UserSecretsClient()
    for _n in ['GITHUB_TOKEN', 'GITHUB_PAT', 'GH_TOKEN', 'github_token']:
        try:
            os.environ['GITHUB_TOKEN'] = _c.get_secret(_n); print('GitHub token loaded from secret', _n); break
        except Exception:
            pass
    else:
        print('NO GitHub secret found under the usual names -> results stay in /kaggle/working/out only')
except Exception as e:
    print('kaggle_secrets unavailable:', e)
"""


def data_build():
    return notebook([
        md("""
# 00 - Build the ISIC data (run ONCE; CPU session is enough)
Builds the 224px image store + `train.csv`/`valid.csv`/`test.csv`, exports the 5 folds, publishes everything as a
Kaggle Dataset and pushes the small CSVs to GitHub. Resumable: attach your previous dataset version as input and
already-built images are reused.

**Before running:** turn Internet ON; optionally add a Kaggle secret `GITHUB_TOKEN` (PAT, repo scope) and attach it;
set `KAGGLE_USER` below. Whole-collection-70 is ~100 GB, so it is capped (`C70_MAX`) and fetched in chunks - a
documented, justified reduction (grading guide Note 1)."""),
        code("KAGGLE_USER = 'YOUR_KAGGLE_USERNAME'   # dataset owner for publish_data.py\n"
             "C70_MAX = 2000        # clean images kept from collection 70 (all malignant + random benign); 0 = all\n"
             "WITH_CHARTS = False   # BP1 only: also fetch ~800 colour-chart images (SONIC); skip unless time allows\n"),
        code(SETUP.replace('{EXTRA_PIP}', 'isic-cli')),
        code(RESTORE_OPTIONAL),
        code("!python build_full_csv.py --raw-tmp-root /kaggle/temp/isic_raw --collection-70-max {C70_MAX} --collection-70-chunks 500"),
        code("!python verify_resize.py --limit 20"),
        code("if WITH_CHARTS:\n    !python build_chart_set.py --raw-tmp-root /kaggle/temp/isic_raw"),
        code("!python export_folds.py"),
        code("!cat data/ISIC/build_report.txt | tail -45; cat data/ISIC/folds/folds_summary.csv"),
        code("# Kaggle API credentials from your secrets (KAGGLE_USERNAME / KAGGLE_KEY must be attached to this notebook)\n"
             "try:\n"
             "    from kaggle_secrets import UserSecretsClient\n"
             "    _c = UserSecretsClient()\n"
             "    os.environ['KAGGLE_USERNAME'] = _c.get_secret('KAGGLE_USERNAME')\n"
             "    os.environ['KAGGLE_KEY'] = _c.get_secret('KAGGLE_KEY')\n"
             "    KAGGLE_USER = os.environ['KAGGLE_USERNAME']\n"
             "    print('Kaggle credentials loaded for', KAGGLE_USER)\n"
             "except Exception as e:\n"
             "    print('no Kaggle secrets -> using KAGGLE_USER from the settings cell;', e)"),
        code("!python publish_data.py --user {KAGGLE_USER} --staging /kaggle/working/publish"),
        code(TOKEN + "\n!python push_artifacts.py --message 'Part I data: CSVs, folds, build report (from Kaggle)'"),
        md("""
**After it finishes:** (1) note the dataset slug in the printed `PUBLISHED:` line (if the CLI publish failed, upload
`/kaggle/working/publish/*` manually at kaggle.com/datasets/new, PRIVATE). (2) Share the dataset with your friends'
accounts (Settings -> Sharing) so they can attach it. (3) Tell Harshit the fold CSVs are on GitHub
(`data/ISIC/folds/`)."""),
    ])


def fold_nb(fold=None, bp4=False):
    if bp4:
        head = ("# 02 - BP4: one longer run vs 30 epochs (fold 0)\n"
                "Same recipe as fold 0 but 100 epochs (seed 200). If the fold-0 log shows > 8 min/epoch, set `EPOCHS = 60`.\n"
                "Needs a GPU (P100 or T4 x2), Internet ON (git clone + pip), the ISIC store Dataset attached.")
        settings = ("FOLD, SEED, EPOCHS, TAG = 0, 200, 100, 'bp4_fold0'\nEVAL_MINUTES = 200\n")
        tag_args = "--seed {SEED} --epochs {EPOCHS} --tag {TAG}"
        eval_args = "--seed {SEED} --epochs {EPOCHS} --tag {TAG} --max-minutes {EVAL_MINUTES}"
    else:
        head = (f"# 01 - Part I, fold {fold}: train -> ID check -> OOD evaluation (all settings, all OOD groups)\n"
                "Standalone: Internet ON, attach the ISIC store Dataset, pick a GPU (P100 or T4 x2), Save & Run All. "
                "Everything lands in `/kaggle/working/out/` (scores, meta, model, log). **Run fold 0 first** and "
                "check `ID task metrics` in the output: balanced accuracy should clearly beat 0.5 before you launch "
                "the other folds.")
        settings = f"FOLD, SEED, EPOCHS, TAG = {fold}, {100 + fold}, 30, 'fold{fold}'\nEVAL_MINUTES = 300\n"
        tag_args = "--epochs {EPOCHS}"
        eval_args = "--epochs {EPOCHS} --max-minutes {EVAL_MINUTES}"
    train_cmd = f"!python run_fold_training.py --fold {{FOLD}} --out-dir /kaggle/working/out {tag_args}"
    push_cmd = "!python push_results.py --out-dir /kaggle/working/out --message 'Part I results: {TAG}'"
    push_cmd = "!python push_results.py --out-dir /kaggle/working/out --message 'Part I results: {TAG}'"
    eval_cmd = f"!python run_ood_eval.py --fold {{FOLD}} --out-dir /kaggle/working/out {eval_args}"
    return notebook([
        md(head),
        code(settings),
        code(SETUP.replace('{EXTRA_PIP}', '')),
        code(RESTORE),
        code(TOKEN),
        code(train_cmd),
        code(push_cmd),
        code(eval_cmd),
        code(push_cmd),
        code("!ls -la /kaggle/working/out /kaggle/working/out/models\n!tail -5 /kaggle/working/out/train_*.log"),
        md("Results are pushed to GitHub automatically: small files -> `outputs/part1_runs/` on the branch, the checkpoint "
           "-> GitHub Release `part1-models` (assets `ResNet18_ISIC-<seed>.pth` + `model_row_<seed>.csv`). The push runs "
           "right after training (the model is safe even if evaluation times out) and again after evaluation."),
    ])


def aggregate_nb():
    return notebook([
        md("""
# 03 - Aggregate Part I / Part III results (CPU session, Internet ON for the git clone)
Reads `outputs/part1_runs/` from the cloned repo (pushed there by the fold notebooks), so no inputs need attaching.
Produces every table/figure in `/kaggle/working/part1` (download it, or run the same command locally after `git pull`)."""),
        code(SETUP.replace('{EXTRA_PIP}', '')),
        code("!ls outputs/part1_runs\n!python aggregate_results.py --inputs outputs/part1_runs --out-dir /kaggle/working/part1 --bootstrap 2000 --paper-csv paper_table2.csv"),
        code("!ls -R /kaggle/working/part1 | head -40"),
        code("# attach the GitHub secrets (Add-ons -> Secrets); pushes tables + figures to outputs/part1/ on the branch\n"
             "!python push_results.py --out-dir /kaggle/working/part1 --dest outputs/part1 --all-files --message 'Part I/III aggregated results'"),
    ])


def push_only_nb():
    return notebook([
        md("""
# 04 - Push-only: rescue results from a finished fold notebook (CPU, Internet ON)
Use when a fold notebook's own GitHub push failed (bad token). Steps: Add Input -> *Notebooks* tab -> pick the
finished fold notebook (its output becomes read-only input), attach your GitHub secrets (Add-ons -> Secrets), Run All.
Tries every attached secret and uses the first one GitHub accepts."""),
        code(SETUP.replace('{EXTRA_PIP}', '')),
        code("import glob\n"
             "hits = glob.glob('/kaggle/input/**/scores_*.npz', recursive=True)\n"
             "assert hits, 'no scores_*.npz under /kaggle/input - add the fold notebook output as input'\n"
             "OUT = os.path.dirname(hits[0]); print('results folder:', OUT)\n"
             "!ls -la {OUT} {OUT}/models"),
        code("!python push_results.py --out-dir {OUT} --message 'Part I results (rescued from finished notebook)'"),
    ])


def push_data_nb():
    return notebook([
        md("""
# 05 - Push the data CSVs + fold files to GitHub (CPU, Internet ON)
Rescue for when notebook 00's own push failed. Attach the published ISIC store Dataset as input and the GitHub
secrets (Add-ons -> Secrets), then Run All. No images are needed (only the CSVs); the folds are re-derived
deterministically by `export_folds.py` (same code `training.py` uses)."""),
        code(SETUP.replace('{EXTRA_PIP}', '')),
        code(RESTORE),
        code("!python export_folds.py\n!cat data/ISIC/folds/folds_summary.csv"),
        code("!python push_artifacts.py --message 'Part I data: CSVs, folds, build report (from Kaggle)'"),
    ])


def recover_all_nb():
    return notebook([
        md("""
# 06 - Recover EVERYTHING (CPU, Internet ON)
One notebook that pushes all finished fold outputs (and the data/fold CSVs) to GitHub and prints a status table.
Add Input: (a) your ISIC store Dataset, (b) every finished fold notebook (Notebooks tab: f0, f1, f2, f3, f4, bp4 -
extra or already-pushed ones are harmless). Attach the GitHub secrets (Add-ons -> Secrets). Run All.
The last cell lists what is on GitHub and which of fold0..fold4, bp4_fold0 are still missing."""),
        code(SETUP.replace('{EXTRA_PIP}', '')),
        code("# data CSVs + folds (skipped automatically if the dataset is not attached)\n"
             "!python restore_store.py --optional && test -f data/ISIC/test.csv && python export_folds.py && "
             "python push_artifacts.py --message 'Part I data: CSVs, folds (from Kaggle)'"),
        code("!python recover_all.py"),
    ])


MV_BRANCH = 'mvtec'          # change to 'main' (here and in run_mvtec_all.py --branch) once the branch is merged
SETUP_MV = SETUP.replace(f'-b {BRANCH} ', f'-b {MV_BRANCH} ')


def mvtec_nb(obj):
    label = {'pill': 'Pill', 'metal_nut': 'Metal nut'}[obj]
    return notebook([
        md(f"""
# 10 - MVTec {label}: train + evaluate all models (GPU), results pushed to GitHub
Part I / H3. Per model (repeat x fold): train ResNet-18 (600 epochs, the repo default) -> evaluate 41 sweep settings on
the hand-annotated ink images -> push scores to `outputs/mvtec_runs/` on branch `{MV_BRANCH}` and the checkpoint to the
GitHub Release `mvtec-models`. Resumable: models already on the branch are skipped, so a restart (or a second session
with the same settings) never repeats work.

**Setup:** Internet ON, GPU (P100 or T4 x2), **Add Input -> an MVTec AD dataset** (search "mvtec ad", folder layout
`pill/`, `metal_nut/`, ...), attach the GitHub secrets (Add-ons -> Secrets). Order of work is repeat-major, so a
partial run still gives complete 5-fold repeats. Run one notebook per object in parallel."""),
        code(f"OBJECT = '{obj}'\nREPEATS = '0 1'      # dataset_seed repeats of the 5-fold split (paper: 5); '0' = 5 models, '0 1' = 10\n"
             "EPOCHS = 600\nMAX_HOURS = 9.5      # stops cleanly between models; everything finished is already pushed\n"),
        code(SETUP_MV.replace('{EXTRA_PIP}', '')),
        code("!python mvtec_build_csv.py"),
        code("!python run_mvtec_all.py --objects {OBJECT} --repeats {REPEATS} --epochs {EPOCHS} "
             "--out-dir /kaggle/working/out --max-hours {MAX_HOURS} --branch " + MV_BRANCH),
        code("!ls -la /kaggle/working/out | head -40"),
    ])


def mvtec_aggregate_nb():
    return notebook([
        md(f"""
# 12 - MVTec aggregate (CPU, Internet ON, attach the GitHub secrets)
Reads `outputs/mvtec_runs/` from branch `{MV_BRANCH}`, writes tables + figure to `/kaggle/working/mvtec` and pushes them
to `outputs/mvtec/`. Run after both object notebooks have pushed (the summary says how many models each object has)."""),
        code(SETUP_MV.replace('{EXTRA_PIP}', '')),
        code("!ls outputs/mvtec_runs | head -5\n!python aggregate_mvtec.py --inputs outputs/mvtec_runs --out-dir /kaggle/working/mvtec --bootstrap 1000"),
        code("!python push_results.py --out-dir /kaggle/working/mvtec --dest outputs/mvtec --all-files --branch " + MV_BRANCH
             + " --message 'MVTec aggregated results (H3)'"),
    ])


def main():
    out = Path('notebooks')
    out.mkdir(exist_ok=True)
    nbs = {'00_data_build.ipynb': data_build()}
    for k in range(5):
        nbs[f'01_part1_fold{k}.ipynb'] = fold_nb(k)
    nbs['02_bp4_longer_run.ipynb'] = fold_nb(bp4=True)
    nbs['03_aggregate.ipynb'] = aggregate_nb()
    nbs['04_push_only.ipynb'] = push_only_nb()
    nbs['05_push_data.ipynb'] = push_data_nb()
    nbs['06_recover_all.ipynb'] = recover_all_nb()
    nbs['10_mvtec_pill.ipynb'] = mvtec_nb('pill')
    nbs['11_mvtec_metal_nut.ipynb'] = mvtec_nb('metal_nut')
    nbs['12_mvtec_aggregate.ipynb'] = mvtec_aggregate_nb()
    for name, nb in nbs.items():
        (out / name).write_text(json.dumps(nb, indent=1), encoding='utf-8')
        print('wrote', out / name)


if __name__ == '__main__':
    main()
