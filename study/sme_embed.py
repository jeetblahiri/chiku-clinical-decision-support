"""Chiku window features on the exact 10-s epochs of the SME study (19 sites, average reference, 125 Hz), in time order.
At most the first 180 epochs plus the 300 sampled there are not needed: every epoch up to 300 evenly spaced ones is kept with its position.
"""

import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
from encoders import REPO, load
from settings import SME_STUDY as SME

OUT = REPO / "data/sme448"
CAP = 300
FIRST = int(__import__("os").environ.get("FIRST", 10**9))  # 90 = opening 15 minutes only


def recordings():
    d = pd.concat(
        [pd.read_csv(SME / f"results/features/{c}_recordings.csv") for c in ("IHBAS", "MAX")],
        ignore_index=True,
    )
    d["path"] = [
        SME / f"preprocessed_{c.lower()}" / s / k / f"{t}.npy"
        for c, s, k, t in zip(d.center, d.split, d.cls, d.stem)
    ]
    return d


def picks(n):
    """First 90 epochs (15 min) always, then evenly spaced ones up to CAP."""
    return (
        np.arange(n)
        if n <= CAP
        else np.unique(np.concatenate([np.arange(90), np.linspace(90, n - 1, CAP - 90).round().astype(int)]))
    )


if __name__ == "__main__":
    d = recordings()
    names = sys.argv[1:]
    M = {n: load(n).to("mps") for n in names}
    F = {n: [] for n in names}
    rec, pos = [], []
    t = time.time()
    keep = ("global", "global_max", "sites", "sites_max")
    for i, p in enumerate(d.path):
        a = np.load(p, mmap_mode="r")
        j = picks(len(a))
        j = j[j < FIRST]
        x = resample_poly(np.asarray(a[j], np.float32) * 1e6, 8, 5, axis=-1).astype(
            np.float32
        )  # MNE volts -> microvolts
        if i % 50 == 0:
            assert 1 < np.median(np.abs(x)) < 200, "input is not in microvolts"
        x = np.clip(x, -3000, 3000)
        k = torch.ones(len(x), 19, dtype=torch.bool, device="mps")
        xt = torch.from_numpy(x).to("mps")
        with torch.no_grad():
            for n, m in M.items():
                F[n].append(
                    np.concatenate(
                        [
                            np.concatenate([b[q].float().cpu().numpy() for q in keep], 1)
                            for b in (
                                m.embed_blocks(xt[s : s + 256], k[s : s + 256]) for s in range(0, len(x), 256)
                            )
                        ]
                    ).astype(np.float32)
                )
        rec.append(np.full(len(j), i))
        pos.append(j)
        if i % 100 == 0:
            print(i, len(d), round(time.time() - t), "s", flush=True)
    rec, pos = np.concatenate(rec), np.concatenate(pos)
    for n in names:
        X = np.concatenate(F[n])
        assert np.isfinite(X).all() and len(X) == len(rec)
        np.savez(OUT / f"{n}.npz", X=X, rec=rec, pos=pos)
        print(n, X.shape)
