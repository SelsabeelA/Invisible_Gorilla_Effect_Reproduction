#!/usr/bin/env python
"""apply_picks.py -- use one of SAM's other two masks for some images, without running SAM again.

sam_masks.py saves all three masks SAM gives per image (candidates/<id>_1.png ... _3.png). If the one it
picked is wrong but another is right, press 1/2/3 on that image in tools/sam_click.html, export clicks.json,
and run this. It copies the chosen candidate into masks/, updates summary.csv and redraws the sheets.
Images with clicked points in the same json are left for sam_masks.py.

Run from the repo root:  python apply_picks.py --out kaggle_outputs/sam_ink --picks clicks.json
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sam_masks import sheets, sort_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True, help='the out_sam folder')
    ap.add_argument('--picks', required=True, help='clicks.json from the click page')
    args = ap.parse_args()

    out = Path(args.out)
    picks = json.loads(Path(args.picks).read_text()).get('_picks', {})
    rows = pd.read_csv(out / 'summary.csv').to_dict('records')
    done = []
    for r in rows:
        k = picks.get(r['id'])
        if k is None:
            continue
        f = out / 'candidates' / f"{r['id']}_{int(k)}.png"
        if not f.is_file():
            print('no candidate', f.name)
            continue
        shutil.copy(f, out / 'masks' / f"{r['id']}.png")
        m = np.array(Image.open(f)) > 0
        r.update({'pick': int(k), 'source': 'picked', 'area_pct': round(100 * m.mean(), 3), 'review': ''})
        done.append(r['id'])
    rows = sort_rows(rows)
    pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)
    sheets(rows, out)
    print(f'applied {len(done)} picks')


if __name__ == '__main__':
    main()
