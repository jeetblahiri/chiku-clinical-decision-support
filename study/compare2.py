"""Comparators on the v2 folds: SME (vech, trajectory), band power, untrained and pretrained Chiku. python compare2.py study|union"""

import sys, warnings
from concurrent.futures import ProcessPoolExecutor
from finetune2 import *
from sme_embed import SME

sys.path.insert(0, str(SME))
from sme_epimim import aggregate as AG, spectral as S

warnings.filterwarnings("ignore")


def one(a):
    which, recs = a
    if which == "study":
        W = np.concatenate([np.load(r, mmap_mode="r")[:80] for r in recs])[:80]
        S.SFREQ = 125.0
    else:
        W = np.concatenate([np.load(REPO / f"data/windows/{r}.npy", mmap_mode="r") for r in recs]).astype(
            np.float64
        )[:60]
        W = W - W.mean(1, keepdims=True)
        S.SFREQ = 200.0
    b = S.band_covariances(np.asarray(W, np.float64))
    return S.featurize_bands(b, "mbvech"), S.featurize_bands(b, "mbpow")


def score(a):
    M, y, c, F, seed = a
    p = np.zeros(len(y))
    for tr, te in F:
        mu, sd, w, b = ridge(M[tr], y[tr], c[tr], seed)
        p[te] = (M[te] - mu) / sd @ w + b
    return p


if __name__ == "__main__":
    which = sys.argv[1]
    pt = cohort2(which)
    y, c = pt.y.to_numpy(), pt.center.to_numpy()
    print(pd.crosstab([pt.center, pt.study], pt.y).to_string(), len(pt))
    reps = range(5)
    with ProcessPoolExecutor(5) as ex:
        E = list(ex.map(one, [(which, r) for r in pt.recs], chunksize=8))
        A = {
            "SME vech trajectory": np.nan_to_num(
                np.stack(list(ex.map(AG._agg_one, [e[0] for e in E], ["trajectory"] * len(E), chunksize=8)))
            ),
            "band power": np.stack([e[1].mean(0) for e in E]),
        }
        J = [(m, r) for m in A for r in reps]
        P = list(ex.map(score, [(A[m], y, c, folds(pt, r), 0) for m, r in J]))
    R = pd.concat(
        [
            pd.DataFrame(dict(model=m, rep=r, pid=pt.pid, center=c, study=pt.study, y=y, p=p))
            for (m, r), p in zip(J, P)
        ]
    )
    R.to_csv(REPO / f"results/{which}_comparators.csv", index=False)
    for s, d in (("all", R), ("study patients", R[R.study == 1])):
        print(s)
        print(
            d.groupby(["model", "rep", "center"])
            .apply(lambda g: roc_auc_score(g.y, g.p))
            .unstack()
            .groupby("model")
            .mean()
            .round(3)
            .to_string()
        )
