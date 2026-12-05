#!/usr/bin/env python
"""push_artifacts.py -- commit + push the small derived artifacts from Kaggle.

Commits BY NAME only (never images, never `git add -A`):
  data/ISIC/train.csv, valid.csv, manifest_full.csv, build_report.txt,
  resize_verification_pairs.csv, data/ISIC/folds/fold_*.csv (when present),
  data/ISIC/metadata/meta_*.csv

Files over 20 MB are excluded from the commit and reported (per the user's
size rule).

Auth: env GITHUB_TOKEN (a PAT with repo scope). In a Kaggle notebook, add it
once via Add-ons -> Secrets (name: GITHUB_TOKEN) and attach the secret to the
notebook; CELL DATA reads it with kaggle_secrets. Without a token the script
commits locally and writes artifacts_to_commit.zip + manual instructions
(download it and the local repo pushes it by name).

UNTESTED until the first run from a Kaggle session.
Run:  python push_artifacts.py --message "..."
"""
import argparse
import glob
import os
import subprocess
import sys
import zipfile

REPO_SLUG = 'SelsabeelA/Invisible_Gorilla_Effect_Reproduction'
EXPLICIT = ['data/ISIC/train.csv', 'data/ISIC/valid.csv', 'data/ISIC/test.csv',
            'data/ISIC/manifest_full.csv', 'data/ISIC/build_report.txt',
            'data/ISIC/resize_verification_pairs.csv']
GLOBS = ['data/ISIC/folds/*.csv', 'data/ISIC/metadata/meta_*.csv']
MAX_BYTES = 20 * 1024 * 1024


def eprint(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def run(argv, token=None):
    r = subprocess.run(argv, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if token:
        out = out.replace(token, '***')
    return r.returncode, out.strip()


def write_zip(staged, name='artifacts_to_commit.zip'):
    with zipfile.ZipFile(name, 'w', zipfile.ZIP_DEFLATED) as z:
        for f, _ in staged:
            z.write(f)
    return name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--message', default='Data artifacts update from Kaggle')
    ap.add_argument('--branch', default='partI-results')
    ap.add_argument('--user', default='SelsabeelA')
    ap.add_argument('--email', default='selsabeel.albaqir@gmail.com')
    args = ap.parse_args()

    if not os.path.isdir('.git'):
        eprint('ERROR: run from the repo root (a .git directory must be here)')
        return 2

    files = []
    for pat in GLOBS:
        files += glob.glob(pat)
    files += [f for f in EXPLICIT if os.path.exists(f)]
    files = sorted(set(files))
    if not files:
        eprint('nothing to commit: none of the artifact files exist')
        return 0

    staged, excluded = [], []
    for f in files:
        size = os.path.getsize(f)
        (excluded if size > MAX_BYTES else staged).append((f, size))
    for f, size in staged:
        print(f'  commit {f}  ({size / 1e6:.2f} MB)')
    for f, size in excluded:
        eprint(f'  EXCLUDED {f}  ({size / 1e6:.2f} MB > 20 MB) -- report to the user')

    rc, out = run(['git', 'add', *[f for f, _ in staged]])
    if rc != 0:
        eprint('git add failed:\n' + out)
        return 2
    rc, _ = run(['git', 'diff', '--cached', '--quiet'])
    if rc == 0:
        print('nothing staged -- artifacts already up to date')
        return 0

    try:
        from push_results import find_valid_token
        token = find_valid_token()
    except Exception:
        token = os.environ.get('GITHUB_TOKEN', '')
    rc, out = run(['git', '-c', f'user.name={args.user}', '-c', f'user.email={args.email}',
                   'commit', '-m', args.message], token=token)
    print(out[-500:] or '(committed)')
    if rc != 0:
        eprint('git commit failed')
        return 2

    if not token:
        zpath = write_zip(staged)
        print(f'\nNO GITHUB_TOKEN -- committed LOCALLY only and wrote {zpath}. Download '
              f'it from the notebook output and tell me; the local repo will unpack and '
              f'push it by name.')
        return 0

    url = f'https://x-access-token:{token}@github.com/{REPO_SLUG}'
    rc, out = run(['git', 'push', url, args.branch], token=token)
    print(out[-600:])
    if rc != 0:
        eprint('push failed (remote may have moved ahead). Re-run the bootstrap git '
               'pull, then this script; if it still fails, use the zip fallback.')
        write_zip(staged)
        return 1
    print('PUSHED to origin/%s.' % args.branch)
    return 0


if __name__ == '__main__':
    sys.exit(main())
