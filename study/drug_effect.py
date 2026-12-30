"""Can the frozen readouts tell a patient on a drug from one off it, within one diagnosis? python drug_effect.py"""

import warnings
from concurrent.futures import ProcessPoolExecutor
from compare2 import *

warnings.filterwarnings("ignore")
STAT = ("mean3", "variability3", "coupling3", "covariance3")


def bank():
    """-> table aligned to patients, dict of feature matrices"""
    d = pd.read_csv(REPO / "data/drugs.csv", keep_default_na=False).set_index("pid")
    A = {}
    for n in [f"{b}_r{i}" for b in ("tuh_distill", "random") for i in range(3)]:
        z = [np.load(REPO / f"data/background_{n}_{p}.npz") for p in ("dev", "lock")]
        pid = np.concatenate([u["pid"] for u in z])
        o = pd.Index(pid).get_indexer(d.index)
        assert (o >= 0).all()
        for k in STAT:
            A[n, k] = np.concatenate([u[k] for u in z])[o]
    f = REPO / "data/raw_features.npz"
    if not f.exists():
        q = cohort2("union").set_index("pid").loc[d.index]
        with ProcessPoolExecutor(6) as ex:
            E = list(ex.map(one, [("union", r) for r in q.recs], chunksize=8))
            s = np.nan_to_num(
                np.stack(list(ex.map(AG._agg_one, [e[0] for e in E], ["trajectory"] * len(E), chunksize=8)))
            )
        np.savez(f, pid=d.index.to_numpy().astype(str), sme=s, power=np.stack([e[1].mean(0) for e in E]))
    z = np.load(f)
    assert (z["pid"] == d.index.to_numpy().astype(str)).all()
    A["raw", "SME"], A["raw", "band power"] = z["sme"], z["power"]
    return d.reset_index(), A


def job(a):
    M, t, c, r = a
    p = np.zeros(len(t))
    s = [f"{i}{j}" for i, j in zip(c, t)]
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=300 + r).split(M, s):
        mu, sd, w, b = ridge(M[tr], t[tr], c[tr], 0)
        p[te] = (M[te] - mu) / sd @ w + b
    return np.array([roc_auc_score(t[c == h], p[c == h]) for h in np.unique(c)])


if __name__ == "__main__":
    d, A = bank()
    FAMS = ("valproate", "levetiracetam", "sodium_channel", "benzodiazepine")
    T = {}
    for n, y in (("epilepsy", 1), ("mimickers", 0)):
        i = np.flatnonzero((d.y == y) & d.status.isin(["free", "exposed"]))
        T[f"{n}: on v off drug"] = (i, (d.status[i] == "exposed").to_numpy(int))
    for f in FAMS:
        on = (d.status == "exposed") & (pd.to_numeric(d[f], errors="coerce") == 1)
        i = np.flatnonzero((d.y == 1) & (on | (d.status == "free")))
        T[f"epilepsy: {f} v off"] = (i, on[i].to_numpy(int))
    M = {"Chiku": ("tuh_distill_r0", "mean3"), "band power": ("raw", "band power"), "SME": ("raw", "SME")}
    J = [(t, m, r) for t in T for m in M for r in range(3)]
    c = d.center.to_numpy()
    with ProcessPoolExecutor(7) as ex:
        R = list(ex.map(job, [(A[M[m]][T[t][0]], T[t][1], c[T[t][0]], r) for t, m, r in J]))
    x = (
        pd.DataFrame(
            [dict(task=t, model=m, IHBAS=v[0], MAX=v[1], mean=v.mean()) for (t, m, r), v in zip(J, R)]
        )
        .groupby(["task", "model"], sort=False)
        .mean()
        .round(3)
    )
    for t, (i, z) in T.items():
        print(
            t,
            {h: (int((z[c[i] == h] == 0).sum()), int((z[c[i] == h] == 1).sum())) for h in ("IHBAS", "MAX")},
            "(off, on)",
        )
    print(x.to_string())
    x.to_csv(REPO / "results/drug_effect.csv")
