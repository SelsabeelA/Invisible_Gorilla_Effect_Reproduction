"""ext2_colours.py -- colour maths and the list of Ext2 conditions (numpy only).

sRGB (D65) <-> CIELAB/LCh and the CIEDE2000 colour difference, written out so nothing extra has to be installed.
The reference colour is the paper's mean lesion colour, RGB (176, 116, 77).
"""
from __future__ import annotations

import numpy as np

LESION_RGB = (176, 116, 77)
_WHITE = np.array([0.95047, 1.0, 1.08883])
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])


def _lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gam(c):
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def rgb_to_lab(rgb):
    xyz = _M @ _lin(np.asarray(rgb, float) / 255.0) / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def lab_to_rgb_unclipped(lab):
    L, a, b = lab
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    return _gam(np.linalg.solve(_M, xyz)) * 255.0


def lch_to_lab(L, C, h):
    return np.array([L, C * np.cos(np.radians(h)), C * np.sin(np.radians(h))])


def lab_to_lch(lab):
    return lab[0], float(np.hypot(lab[1], lab[2])), float(np.degrees(np.arctan2(lab[2], lab[1])) % 360)


def in_gamut_lch(L, C, h):
    """Largest chroma <= C that still fits in sRGB at this L and h, and its RGB."""
    for c in np.linspace(C, 0, 141):
        rgb = lab_to_rgb_unclipped(lch_to_lab(L, c, h))
        if np.all(rgb >= -0.5) and np.all(rgb <= 255.5):
            return float(c), np.clip(np.round(rgb), 0, 255).astype(int)
    return 0.0, np.clip(np.round(lab_to_rgb_unclipped(lch_to_lab(L, 0, h))), 0, 255).astype(int)


def ciede2000(lab1, lab2):
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360 if C1p else 0.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360 if C2p else 0.0
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0.0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    else:
        hbp = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dtheta = 30 * np.exp(-((hbp - 275) / 25) ** 2)
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return float(np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh)))


def conditions(width=4):
    """Ext2 conditions: a hue sweep and a lightness sweep around the lesion colour, plus a size sweep."""
    L0, C0, h0 = lab_to_lch(rgb_to_lab(LESION_RGB))
    rows = []

    def add(name, sweep, L, C, h, w, rgb=None):
        if rgb is None:
            C, rgb = in_gamut_lch(L, C, h)
        lab = rgb_to_lab(rgb)
        rows.append({'cond': name, 'sweep': sweep, 'L': round(float(lab[0]), 1),
                     'C': round(lab_to_lch(lab)[1], 1), 'h': round(lab_to_lch(lab)[2], 1),
                     'R': int(rgb[0]), 'G': int(rgb[1]), 'B': int(rgb[2]), 'width': w,
                     'dE2000': round(ciede2000(rgb_to_lab(LESION_RGB), lab), 2),
                     'dRGB': round(float(np.linalg.norm(np.asarray(rgb, float) - LESION_RGB)), 1)})

    for h in range(0, 360, 30):
        add(f'syn_hue{h:03d}', 'hue', L0, C0, h, width)
    for L in (15, 30, 45, 60, 75, 90):
        add(f'syn_L{L}', 'lightness', L, C0, h0, width)
    for w in (2, 4, 8):
        add(f'syn_lesion_w{w}', 'size', L0, C0, h0, w, rgb=np.array(LESION_RGB))
        add(f'syn_black_w{w}', 'size', 0, 0, 0, w, rgb=np.array((20, 20, 20)))
    return rows
