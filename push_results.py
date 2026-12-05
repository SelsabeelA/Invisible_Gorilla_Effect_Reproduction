#!/usr/bin/env python
"""push_results.py -- publish a fold's results from a Kaggle notebook to GitHub (no manual downloads).

  * small files (scores_*.npz, meta_*.json, failures_*.csv, train_summary_*.json, train_*.log,
    model_row_*.csv) are committed BY NAME to outputs/part1_runs/ on the branch, via a fresh clone so the
    notebook's dirty working tree (restored CSVs) can never block the push; concurrent pushes from
    several notebooks are retried with `git pull --rebase`.
  * model checkpoints (*.pth, ~45 MB) go to a GitHub Release (default tag `part1-models`) as assets,
    because checkpoints do not belong in plain git. Re-uploading a name replaces the asset.

Auth: env GITHUB_TOKEN (a PAT with repo scope; the notebooks read it from the Kaggle secret).
Safe to call several times (after training and again after evaluation).
Run:  python push_results.py --out-dir /kaggle/working/out
"""
import argparse
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_SLUG = 'SelsabeelA/Invisible_Gorilla_Effect_Reproduction'
SMALL = ['scores_*.npz', 'meta_*.json', 'failures_*.csv', 'train_summary_*.json', 'train_*.log']
WARN_BYTES = 20 * 1024 * 1024
MAX_BYTES = 90 * 1024 * 1024


def run(argv, cwd=None, token=''):
    r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    return r.returncode, out.replace(token, '***') if token else out


def gh(method, url, token, data=None, ctype='application/json', timeout=600):
    headers = {'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json',
               'Content-Type': ctype, 'User-Agent': 'ige-push-results'}
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:
        return e.code, {'error': e.read().decode(errors='replace')[:300]}


def get_release(token, tag, branch):
    api = f'https://api.github.com/repos/{REPO_SLUG}/releases'
    for _ in range(4):
        code, rel = gh('GET', f'{api}/tags/{tag}', token)
        if code == 200:
            return rel
        code, rel = gh('POST', api, token, {'tag_name': tag, 'target_commitish': branch,
                                            'name': 'Part I model checkpoints',
                                            'body': 'ResNet-18 fold checkpoints (+ registry rows) from the Kaggle runs.'})
        if code in (200, 201):
            return rel
        time.sleep(2 + random.random() * 3)           # lost a creation race -> re-GET
    raise RuntimeError(f'cannot get/create release {tag}')


def upload_asset(token, rel, path: Path):
    for a in rel.get('assets', []):
        if a['name'] == path.name:
            gh('DELETE', f'https://api.github.com/repos/{REPO_SLUG}/releases/assets/{a["id"]}', token)
    url = rel['upload_url'].split('{')[0] + f'?name={path.name}'
    code, resp = gh('POST', url, token, data=path.read_bytes(), ctype='application/octet-stream', timeout=1800)
    ok = code in (200, 201)
    print(f'  release asset {path.name} ({path.stat().st_size / 1e6:.1f} MB): {"OK" if ok else f"FAILED {code} {resp}"}')
    return ok


SECRET_NAMES = ['GITHUB_PAT', 'GIT_TOKEN', 'GITHUB_TOKEN', 'GH_TOKEN', 'github_token']


def find_valid_token() -> str:
    """Try the env token, then every plausible Kaggle secret; return the first one GitHub accepts."""
    cands = [('env GITHUB_TOKEN', os.environ.get('GITHUB_TOKEN', ''))]
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for n in SECRET_NAMES:
            try:
                cands.append((f'secret {n}', client.get_secret(n)))
            except Exception:
                pass
    except Exception:
        pass
    seen = set()
    for label, tok in cands:
        tok = (tok or '').strip().strip('"').strip("'")
        if not tok or tok in seen:
            continue
        seen.add(tok)
        code, resp = gh('GET', f'https://api.github.com/repos/{REPO_SLUG}', tok, timeout=30)
        # the API's `permissions.push` reflects the owner's role even for scope-less tokens on a public repo, so
        # do what a push does: ask git's receive-pack endpoint for the advertisement (403 without write access)
        can_push = False
        if code == 200:
            import base64
            auth = base64.b64encode(f'x-access-token:{tok}'.encode()).decode()
            req = urllib.request.Request(f'https://github.com/{REPO_SLUG}.git/info/refs?service=git-receive-pack',
                                         headers={'Authorization': f'Basic {auth}', 'User-Agent': 'git/2.40'})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    can_push = r.status == 200
            except urllib.error.HTTPError as e:
                code = e.code
            except Exception:
                pass
        print(f'  token from {label}: HTTP {code}, ' + ('CAN PUSH' if can_push else
              'read-only / no repo scope -> skipped (recreate it with `repo` scope)' if code == 200 else 'rejected'))
        if can_push:
            return tok
    return ''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--branch', default='partI-results')
    ap.add_argument('--release-tag', default='part1-models')
    ap.add_argument('--dest', default='outputs/part1_runs')
    ap.add_argument('--user', default='SelsabeelA')
    ap.add_argument('--email', default='selsabeel.albaqir@gmail.com')
    ap.add_argument('--message', default='Part I results from Kaggle')
    ap.add_argument('--all-files', action='store_true', help='push every file in --out-dir (no name filter)')
    args = ap.parse_args()

    token = find_valid_token()
    out = Path(args.out_dir)
    small = sorted({Path(p) for pat in SMALL for p in glob.glob(str(out / pat))})
    small += sorted(Path(p) for p in glob.glob(str(out / 'models' / 'model_row_*.csv')))
    if args.all_files:      # e.g. the aggregated tables/figures: push every file in the folder (flat)
        small = sorted(p for p in out.rglob('*') if p.is_file())
    ckpts = sorted(Path(p) for p in glob.glob(str(out / 'models' / '*.pth')))
    if not (small or ckpts):
        print(f'nothing to push in {out}')
        return 0
    if not token:
        print('NO GITHUB_TOKEN in the environment -> nothing pushed. Add the Kaggle secret and attach it '
              '(the notebook cell reads it); outputs stay in /kaggle/working/out.')
        return 1

    ok_all = True
    work = Path(tempfile.mkdtemp(prefix='push_clone_'))
    url = f'https://x-access-token:{token}@github.com/{REPO_SLUG}'
    code, msg = run(['git', 'clone', '-q', '--depth', '1', '-b', args.branch, url, str(work / 'r')], token=token)
    if code != 0:
        print('clone failed:', msg)
        return 2
    repo = work / 'r'
    dest = repo / args.dest
    dest.mkdir(parents=True, exist_ok=True)
    names = []
    for f in small:
        size = f.stat().st_size
        if size > MAX_BYTES:
            print(f'  SKIPPED {f.name}: {size / 1e6:.1f} MB > 90 MB (GitHub limit is 100 MB)')
            ok_all = False
            continue
        if size > WARN_BYTES:
            print(f'  NOTE {f.name} is {size / 1e6:.1f} MB (> 20 MB rule) -- pushing anyway, it is the raw-score file')
        shutil.copy2(f, dest / f.name)
        names.append(f'{args.dest}/{f.name}')
    if names:
        run(['git', 'add', '--', *names], cwd=repo)
        code, _ = run(['git', 'diff', '--cached', '--quiet'], cwd=repo)
        if code == 0:
            print('git: results already up to date')
        else:
            run(['git', '-c', f'user.name={args.user}', '-c', f'user.email={args.email}', 'commit', '-q',
                 '-m', args.message], cwd=repo)
            pushed = False
            for attempt in range(8):
                code, msg = run(['git', 'push', url, args.branch], cwd=repo, token=token)
                if code == 0:
                    pushed = True
                    break
                run(['git', 'pull', '--rebase', '-q', url, args.branch], cwd=repo, token=token)
                time.sleep(2 + random.random() * 6)
            print(f'git push of {len(names)} file(s): {"OK" if pushed else "FAILED " + msg[-200:]}')
            ok_all &= pushed
    if ckpts:
        try:
            rel = get_release(token, args.release_tag, args.branch)
            for f in ckpts + [p for p in small if p.name.startswith('model_row_')]:
                ok_all &= upload_asset(token, rel, f)
        except Exception as exc:
            print('release upload failed:', str(exc).replace(token, '***'))
            ok_all = False
    shutil.rmtree(work, ignore_errors=True)
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
