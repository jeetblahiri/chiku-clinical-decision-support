"""Within-hospital AUC of each comparison in the drug-controlled training, with patient bootstrap. python drug_report.py"""

import glob, pickle
from scipy.stats import rankdata
from drug_train import *


def zs(p, c):
    return np.select(
        [c == h for h in np.unique(c)], [(p - p[c == h].mean()) / p[c == h].std() for h in np.unique(c)]
    )


def ra(y, p):
    n = y.sum()
    return (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def scores(d):
    P = {}
    for f in ("main", "rest"):
        g = REPO / f"results/drug_{f}.pkl"
        if g.exists():
            pid, q = pickle.load(open(g, "rb"))
            assert (pid == d.pid.to_numpy()).all()
            P |= q
    c = d.center.to_numpy()
    S = {}
    av = lambda t, ks: np.stack([np.mean([zs(P[t, k][r], c) for k in ks], 0) for r in range(5)])
    for t in ("T1", "T2", "T3"):
        S[t, "Chiku mean"] = av(t, [(f"tuh_distill_r{i}", "mean3") for i in range(3)])
        S[t, "SME"] = av(t, [("raw", "SME")])
        S[t, "band power"] = av(t, [("raw", "band power")])
        S[t, "Chiku + SME"] = np.stack([zs(a, c) + zs(b, c) for a, b in zip(S[t, "Chiku mean"], S[t, "SME"])])
        if (t, ("random_r0", "mean3")) in P:
            S[t, "Chiku-background"] = av(t, [(f"tuh_distill_r{i}", k) for i in range(3) for k in STAT])
            S[t, "untrained mean"] = av(t, [(f"random_r{i}", "mean3") for i in range(3)])
            S[t, "untrained-background"] = av(t, [(f"random_r{i}", k) for i in range(3) for k in STAT])
    fs = sorted(glob.glob(str(REPO / "results/drug_ft_*.csv")))
    for e, n in ((0, "same split, frozen"), (10, "same split, all weights")):
        if fs:
            S["T2", f"{n} ({len(fs)} enc)"] = np.mean(
                [
                    zs(q[q.epoch == e].set_index("pid").p.reindex(d.pid).to_numpy(), c)
                    for q in map(pd.read_csv, fs)
                ],
                0,
            )[None]
    return S


def boot(d, n=1000, seed=0):
    k = (d.center + d.y.astype(str) + d.status).to_numpy()
    rng = np.random.default_rng(seed)
    C = [np.flatnonzero(k == u) for u in np.unique(k)]
    return [np.concatenate([rng.choice(i, len(i)) for i in C]) for _ in range(n)]


def auc(d, S, keep, i=None):
    y, c = d.y.to_numpy(), d.center.to_numpy()
    i = np.arange(len(y)) if i is None else i
    i = i[keep[i]]
    return [np.mean([ra(y[j], p[j]) for p in S]) for h in ("IHBAS", "MAX") for j in [i[c[i] == h]]]


def line(a):
    n, S, keep, d, B = a
    v = auc(d, S, keep)
    b = np.array([np.mean(auc(d, S[:2], keep, i)) for i in B])
    return n, v, b


if __name__ == "__main__":
    d = pd.read_csv(REPO / "data/drugs.csv", keep_default_na=False)
    S = scores(d)
    G = groups_(d)
    B = boot(d, 500)
    with ProcessPoolExecutor(7) as ex:
        R = list(ex.map(line, [((t, m, g), v, k, d, B) for g, k in G.items() for (t, m), v in S.items()]))
    x = pd.DataFrame(
        [
            dict(
                test=n[2],
                train=n[0],
                model=n[1],
                IHBAS=v[0],
                MAX=v[1],
                mean=np.mean(v),
                lo=np.quantile(b, 0.025),
                hi=np.quantile(b, 0.975),
            )
            for n, v, b in R
        ]
    ).round(3)
    x.to_csv(REPO / "results/drug_report.csv", index=False)
    for g in G:
        print("\n" + g)
        print(x[x.test == g].drop(columns="test").to_string(index=False))
