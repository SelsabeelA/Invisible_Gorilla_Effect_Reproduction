"""ige_lib.py -- definitions shared by the Part I / Part III scripts (no torch import).

OOD_SETS: every OOD image group we score. All groups are scored in ONE pass (one OOD loader =
their union) and split by image path afterwards, so AUROC per group costs nothing extra.
"""
from __future__ import annotations

from pathlib import Path

INK_PREFIX = '../../data/ISIC_collection_processed/'

# role: 'similar' = artefact colour close to the red-brown lesion ROI; 'dissimilar' = far from it.
# Chart groups use the <10%-coverage lists (artefact small, as in the paper). Which chart colours
# count as similar/dissimilar is OUR assumption (red vs blue); change here if the paper says otherwise.
OOD_SETS = {
    'ink_red':    {'file': 'Ink_annotations/red.txt',   'role': 'similar',    'artefact': 'ink'},
    'ink_black':  {'file': 'Ink_annotations/black.txt', 'role': 'dissimilar', 'artefact': 'ink'},
    'ink_green':  {'file': 'Ink_annotations/green.txt', 'role': 'dissimilar', 'artefact': 'ink'},
    'chart_red':  {'file': 'Colour_chart/below_10p_coverage/red.txt',  'role': 'similar',    'artefact': 'chart'},
    'chart_blue': {'file': 'Colour_chart/below_10p_coverage/blue.txt', 'role': 'dissimilar', 'artefact': 'chart'},
}

CONFIDENCE_METHODS = ['MCP', 'ODIN', 'ReAct', 'ViM', 'SHE', 'gradnorm']
FEATURE_METHODS = ['mahalanobis', 'KNN', 'FeatureNorm', 'GRAM']
FAMILY = {**{m: 'confidence' for m in CONFIDENCE_METHODS}, **{m: 'feature' for m in FEATURE_METHODS}}


def read_list(path) -> list:
    with open(path, 'r', encoding='utf-8') as fh:
        return [ln.strip().strip(',') for ln in fh if ln.strip()]


def norm_path(p: str) -> str:
    return p[len(INK_PREFIX):] if p.startswith(INK_PREFIX) else p


def load_ood_membership(isic_root='data/ISIC') -> dict:
    """{relative image path: sorted list of OOD_SETS names}. Missing list files are skipped."""
    ann = Path(isic_root) / 'annotations'
    members = {}
    for name, spec in OOD_SETS.items():
        f = ann / spec['file']
        if not f.is_file():
            continue
        for p in read_list(f):
            members.setdefault(norm_path(p), set()).add(name)
    return {p: sorted(s) for p, s in members.items()}


def store_ok(isic_root, rel: str) -> bool:
    return (Path(isic_root) / rel).is_file()
