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
# restore the 224px ISIC image store + CSVs from the attached Kaggle Dataset (Add Input -> your dataset)
import glob, shutil
tars = glob.glob('/kaggle/input/*/isic_store_224.tar')
assert tars, 'Attach the ISIC store Kaggle Dataset (right panel -> Add Input) before running'
src = os.path.dirname(tars[0]); print('using', src)
!tar -xf {tars[0]} -C data/ISIC/
for f in ['train.csv', 'valid.csv', 'test.csv']:
    if os.path.exists(f'{src}/{f}'):
        shutil.copy(f'{src}/{f}', 'data/ISIC/')
!ls data/ISIC | head -30
"""

RESTORE_OPTIONAL = """
# resume from a previous dataset version if one is attached (otherwise build from scratch)
import glob, shutil
tars = glob.glob('/kaggle/input/*/isic_store_224.tar')
if tars:
    src = os.path.dirname(tars[0]); print('resuming from', src)
    !tar -xf {tars[0]} -C data/ISIC/
    for f in ['train.csv', 'valid.csv', 'test.csv']:
        if os.path.exists(f'{src}/{f}'):
            shutil.copy(f'{src}/{f}', 'data/ISIC/')
else:
    print('no previous store attached -> building from scratch')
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
        code("!ls outputs/part1_runs\n!python aggregate_results.py --inputs outputs/part1_runs --out-dir /kaggle/working/part1 --bootstrap 2000"),
        code("!ls -R /kaggle/working/part1 | head -40"),
    ])


def main():
    out = Path('notebooks')
    out.mkdir(exist_ok=True)
    nbs = {'00_data_build.ipynb': data_build()}
    for k in range(5):
        nbs[f'01_part1_fold{k}.ipynb'] = fold_nb(k)
    nbs['02_bp4_longer_run.ipynb'] = fold_nb(bp4=True)
    nbs['03_aggregate.ipynb'] = aggregate_nb()
    for name, nb in nbs.items():
        (out / name).write_text(json.dumps(nb, indent=1), encoding='utf-8')
        print('wrote', out / name)


if __name__ == '__main__':
    main()
