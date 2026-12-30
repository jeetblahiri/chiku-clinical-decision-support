"""Minimal EDF/EDF+ reader. Reads only the 19 sites, splits at EDF+D gaps, never returns patient fields."""

import re
from fractions import Fraction
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

CH = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
]
UP = {c.upper(): i for i, c in enumerate(CH)}
ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
FS, WIN = 200, 2000


def canon(lab):
    n = lab.strip().upper()
    n = n[4:] if n.startswith("EEG ") else n
    n = n.split("-")[0].strip()
    return UP.get(ALIAS.get(n, n))


def segments(path, max_s):
    """-> list of (x [19, T] uV, fs), channel mask; one entry per contiguous stretch in the first max_s seconds."""
    with open(path, "rb") as h:
        b = h.read(256)
        ns = int(b[252:256])
        hh = h.read(256 * ns)
    fld = lambda off, w: [
        hh[ns * off + i * w : ns * off + (i + 1) * w].decode("latin1").strip() for i in range(ns)
    ]
    lab, unit = fld(0, 16), fld(96, 8)
    pmin, pmax, dmin, dmax = (np.array([float(v) for v in fld(o, 8)]) for o in (104, 112, 120, 128))
    spr = np.array([int(v) for v in fld(216, 8)])
    hb, nr, rd = int(b[184:192]), int(b[236:244]), float(b[244:252])
    stride = int(spr.sum())
    raw = np.memmap(path, dtype="<i2", mode="r", offset=hb)
    nr = min(nr, len(raw) // stride) if nr > 0 else len(raw) // stride
    nr = min(nr, int(np.ceil(max_s / rd)))
    raw = raw[: nr * stride].reshape(nr, stride)
    off = np.concatenate([[0], np.cumsum(spr)])
    idx = {}
    for i, l in enumerate(lab):
        c = canon(l)
        if c is not None and c not in idx:
            idx[c] = i
    if len(idx) < 16:
        return [], None
    k0 = spr[next(iter(idx.values()))]
    fs = k0 / rd
    x, mask = np.zeros((19, nr * k0)), np.zeros(19, bool)
    for c, i in idx.items():
        if spr[i] != k0:
            continue
        g = (
            (pmax[i] - pmin[i])
            / (dmax[i] - dmin[i])
            * {"mv": 1e3, "v": 1e6}.get(unit[i].lower(), 1.0)
        )
        x[c] = (raw[:, off[i] : off[i + 1]].reshape(-1) - dmin[i]) * g + pmin[i] * {
            "mv": 1e3,
            "v": 1e6,
        }.get(unit[i].lower(), 1.0)
        mask[c] = True
    cuts = [0, nr]
    if b[192:236].decode("latin1").strip().startswith("EDF+D"):
        a = next(i for i, l in enumerate(lab) if "Annotations" in l)
        on = [re.match(rb"([+-][\d.]+)", raw[r, off[a] : off[a + 1]].tobytes()) for r in range(nr)]
        if all(on):
            on = np.array([float(m.group(1)) for m in on])
            cuts = [0] + [r for r in range(1, nr) if abs(on[r] - on[r - 1] - rd) > 0.01] + [nr]
    return [(x[:, p * k0 : q * k0], fs) for p, q in zip(cuts, cuts[1:]) if (q - p) * rd >= 14], mask


def condition(x, fs):
    x = sosfiltfilt(butter(4, [0.5, 45.0], btype="band", fs=fs, output="sos"), x, axis=-1)
    if fs > 105:
        x = filtfilt(*iirnotch(50.0, 30.0, fs), x, axis=-1)
    fr = Fraction(FS / fs).limit_denominator(1000)
    return x if fr == 1 else resample_poly(x, fr.numerator, fr.denominator, axis=-1)
