#!/usr/bin/env python
"""recover_all.py -- find EVERY finished fold notebook output attached under /kaggle/input, push each one to
GitHub (push_results.py), then print a status table of what is now on the repo / release.

Attach as inputs (Add Input -> Notebooks) all the finished fold notebooks (f0..f4, bp4); order does not matter,
attaching extra or already-pushed ones is harmless (pushing is idempotent).
Run:  python recover_all.py [--input /kaggle/input]
"""
import argparse
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

from push_results import REPO_SLUG, find_valid_token, gh


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--branch', default='partI-results')
    args = ap.parse_args()

    dirs = sorted({os.path.dirname(p) for pat in ('train_*.log', 'scores_*.npz', 'meta_*.json')
                   for p in glob.glob(os.path.join(args.input, '**', pat), recursive=True)})
    # a dir that only holds models/ (no logs) is covered by its parent's push
    print(f'found {len(dirs)} result folder(s):')
    for d in dirs:
        print('  ', d)
    if not dirs:
        print('NOTHING found: attach the finished fold notebooks via Add Input -> Notebooks.')
        return 1

    for d in dirs:
        print(f'\n=== pushing {d}')
        subprocess.run([sys.executable, 'push_results.py', '--out-dir', d,
                        '--message', f'Part I results recovered from {Path(d).parent.name or d}'])

    token = find_valid_token()
    if not token:
        print('no valid token -> cannot print status')
        return 1
    code, listing = gh('GET', f'https://api.github.com/repos/{REPO_SLUG}/contents/outputs/part1_runs?ref={args.branch}', token)
    names = [f['name'] for f in listing] if code == 200 and isinstance(listing, list) else []
    code, rel = gh('GET', f'https://api.github.com/repos/{REPO_SLUG}/releases/tags/part1-models', token)
    assets = [a['name'] for a in rel.get('assets', [])] if code == 200 else []

    tags = sorted({m.group(1) for n in names for m in [re.match(r'(?:scores|meta|failures|train_summary|train)_(.+)\.(?:npz|json|csv|log)$', n)] if m})
    print('\n=== STATUS ON GITHUB (outputs/part1_runs + release part1-models)')
    print(f'{"tag":<14}{"scores":<8}{"meta":<6}{"train log":<10}{"model":<6}')
    for t in tags:
        seed = 200 if t.startswith('bp4') else 100 + int(re.sub(r'\D', '', t) or 0)
        has = lambda pre, ext: f'{pre}_{t}.{ext}' in names
        model = f'ResNet18_ISIC-{seed}.pth' in assets
        print(f'{t:<14}{"yes" if has("scores","npz") else "NO":<8}{"yes" if has("meta","json") else "NO":<6}'
              f'{"yes" if has("train","log") else "NO":<10}{"yes" if model else "NO":<6}')
    print('release assets:', ', '.join(sorted(assets)) or 'NONE')
    print('expected tags: fold0 fold1 fold2 fold3 fold4 bp4_fold0 -> missing:',
          [t for t in ['fold0', 'fold1', 'fold2', 'fold3', 'fold4', 'bp4_fold0'] if t not in tags] or 'none')
    return 0


if __name__ == '__main__':
    sys.exit(main())
