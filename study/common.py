"""Cohort loading, patient-level features, weights and metrics."""

import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]


def cohort(labels="strict"):
    d = pd.read_csv(REPO / "data/cohort.csv", keep_default_na=False)
    idx = json.load(open(REPO / "data/windows_index.json"))
    d = d[d.rec.map(lambda r: "n" in idx.get(r, {}))]
    drop = ("both labels", "duplicate") + (("seizure wording", "not epilepsy") if labels == "strict" else ())
    d = d[~d.exclude.isin(drop)].copy()
    for k in ("total", "good", "fs", "rms", "segs"):
        d[k] = d.rec.map(lambda r: idx[r].get(k))
    d["age"] = pd.to_numeric(d.age, errors="coerce")
    return d.reset_index(drop=True)


def patients(d):
    return d.drop_duplicates("pid").reset_index(drop=True)


BLOCKS = {
    "chiku": ("global", "global_max", "sites", "sites_max"),
    "analytic": ("power", "laplacian", "csd"),
    "power": ("power",),
}


def features(name, d, pt, blocks=None):
    """Mean over a recording's windows, then over a patient's recordings."""
    z = np.load(REPO / f"data/embeddings/{name.replace('power', 'analytic')}.npz")
    blocks = blocks or BLOCKS.get(name.split("@")[0], BLOCKS["chiku"])
    n = np.bincount(z["rec"])
    F = []
    for b in blocks:
        v = z[b].astype(np.float64)
        c = np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, 0)])
        e = np.cumsum(n)
        F.append((c[e] - c[e - n]) / n[:, None])
    pos = {r: i for i, r in enumerate(z["recs"])}
    X = np.concatenate(F, 1)
    g = d.groupby("pid").rec.apply(list)
    return np.stack([X[[pos[r] for r in g[p]]].mean(0) for p in pt.pid])


def balance(center, y):
    """Every centre x class cell gets equal total weight inside its centre, so centre carries no label information."""
    w = np.zeros(len(y))
    for c in np.unique(center):
        for k in (0, 1):
            m = (center == c) & (y == k)
            if m.any():
                w[m] = (center == c).sum() / 2 / m.sum()
    return w


def cauc(y, p, center):
    return float(np.mean([roc_auc_score(y[center == c], p[center == c]) for c in np.unique(center)]))


def operating(y, p, t):
    h = p >= t
    se, sp = h[y == 1].mean(), (~h[y == 0]).mean()
    return dict(
        sens=se,
        spec=sp,
        bacc=(se + sp) / 2,
        ppv=y[h].mean() if h.any() else np.nan,
        npv=1 - y[~h].mean() if (~h).any() else np.nan,
    )


def youden(y, p, w):
    o = np.argsort(-p)
    tp = np.cumsum(w[o] * y[o]) / (w * y).sum()
    fp = np.cumsum(w[o] * (1 - y[o])) / (w * (1 - y)).sum()
    return p[o][np.argmax(tp - fp)]
