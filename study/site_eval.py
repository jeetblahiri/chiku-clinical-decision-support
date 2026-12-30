"""Every arm per hospital, paired patient bootstrap. python site_eval.py"""

import sys, numpy as np, pandas as pd
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D = REPO / "data/site"
S = REPO / "data/private/seq"
L = np.load(S / "labels.npz")
y, c, FO = L["y"], L["c"].astype(str), L["fold"]
g = np.load(S / "group.npy")
K = np.ones(len(y), bool)
for u in np.unique(g):
    i = np.flatnonzero(g == u)
    if len(i) > 1:
        K[i if len(set(y[i])) > 1 else i[1:]] = False


def load():
    X = {}
    for n in ("S0", "A0", "A1", "AB"):
        if (D / f"fz_{n}.npz").exists():
            z = np.load(D / f"fz_{n}.npz")
            X |= {(n, "frozen", a): z[a] for a in z.files}
        T = {}
        for f in sorted(D.glob(f"tn_{n}_*.npz")):
            z = np.load(f)
            [T.setdefault(a, {}).__setitem__(int(f.name.split("_")[2]), z[a]) for a in z.files]
        X |= {(n, "tuned", a): np.stack([v[r] for r in sorted(v)]) for a, v in T.items()}
    for k in ("frozen", "tuned"):
        for a in ("joint", "own", "joint then own"):
            if ("A0", k, a) in X and ("A1", k, a) in X:
                m = min(len(X["A0", k, a]), len(X["A1", k, a]))
                p, q = X["A0", k, a][:m], X["A1", k, a][:m]
                X["own archive", k, a], X["wrong archive", k, a] = np.where(c == "0", p, q), np.where(
                    c == "0", q, p
                )
    return X


def aucs(s, yy, W):
    """weighted AUC for many bootstrap weights: s [n], W [B, n]"""
    o = np.argsort(s)
    s, yy, W = s[o], yy[o], W[:, o]
    _, inv = np.unique(s, return_inverse=True)
    n = W * (yy == 0)
    m = inv.max() + 1
    e = np.zeros((len(W), m))
    [np.add.at(e[b], inv, n[b]) for b in range(len(W))]
    cum = np.cumsum(e, 1) - e / 2
    p = W * (yy == 1)
    return (p * cum[:, inv]).sum(1) / p.sum(1) / n.sum(1)


W = {}
for h in "01":
    i = np.flatnonzero((c == h) & K)
    r = np.random.default_rng(0)
    w = np.ones((2001, len(i)))
    for v in (0, 1):
        j = np.flatnonzero(y[i] == v)
        w[1:, j] = r.multinomial(len(j), np.full(len(j), 1 / len(j)), 2000)
    W[h] = (i, w)
B = {}


def bt(X, k, h):
    if (k, h) not in B:
        i, w = W[h]
        B[k, h] = np.stack([aucs(s[i], y[i], w) for s in X[k]])
    return B[k, h]


def diff(X, a, b, t):
    o = []
    m = min(len(X[a]), len(X[b]))
    for h, n in (("0", "IHBAS"), ("1", "MAX")):
        u, v = bt(X, a, h)[:m], bt(X, b, h)[:m]
        e = u.mean(0) - v.mean(0)
        o.append((u.mean(0)[0], v.mean(0)[0], e))
        lo, hi = np.quantile(e[1:], [0.025, 0.975])
        print(
            f"{t:58}{n:6}{o[-1][0]:.3f} v {o[-1][1]:.3f}  {e[0]:+.3f} [{lo:+.3f}, {hi:+.3f}] up in {int((u[:, 0] > v[:, 0]).sum())}/{m}"
        )
    e = (o[0][2] + o[1][2]) / 2
    lo, hi = np.quantile(e[1:], [0.025, 0.975])
    print(
        f"{t:58}{'both':6}{(o[0][0] + o[1][0]) / 2:.3f} v {(o[0][1] + o[1][1]) / 2:.3f}  {e[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    )


if __name__ == "__main__":
    X = load()
    print("patients", K.sum(), "| AUC, mean of partitions")
    q = pd.DataFrame(
        [
            dict(
                encoder=k[0],
                form=k[1],
                training=k[2],
                n=len(v),
                IHBAS=bt(X, k, "0")[:, 0].mean(),
                MAX=bt(X, k, "1")[:, 0].mean(),
            )
            for k, v in X.items()
        ]
    )
    q["mean"] = (q.IHBAS + q.MAX) / 2
    print(q.round(3).to_string(index=False))
    q.to_csv(REPO / "results/site.csv", index=False)
    J = ("S0", "tuned", "joint")
    for a, b, t in (
        (("S0", "tuned", "own"), J, "PRIMARY 1: own v joint, fine-tuned"),
        (("own archive", "tuned", "own"), J, "PRIMARY 2: own archive + own fine-tuning v joint"),
        (("S0", "tuned", "joint then own"), J, "joint then own v joint"),
        (("S0", "tuned", "own"), ("S0", "frozen", "own"), "own: fine-tuned v frozen"),
        (("S0", "frozen", "own"), ("S0", "frozen", "joint"), "frozen: own v joint"),
        (("S0", "frozen", "own"), ("S0", "frozen", "joint cut"), "frozen: own v joint of the same size"),
        (("S0", "frozen", "own"), ("S0", "frozen", "other"), "frozen: own v other hospital"),
        (("own archive", "frozen", "own"), ("S0", "frozen", "own"), "frozen own: own archive v public"),
        (("own archive", "tuned", "joint"), J, "joint fine-tuned: own archive v public"),
        (
            ("own archive", "tuned", "own"),
            ("wrong archive", "tuned", "own"),
            "own fine-tuned: own archive v wrong archive",
        ),
        (("AB", "tuned", "joint"), J, "joint fine-tuned: both archives v public"),
    ):
        if a in X and b in X:
            diff(X, a, b, t)
