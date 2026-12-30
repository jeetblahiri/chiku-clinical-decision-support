"""What the frozen features contain, and calm against sharp windows. python learned.py -> results/learned.csv|txt"""

import sys, warnings

warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import kurtosis
from sklearn.linear_model import RidgeCV
from decision import *

NM = [
    "signal power",
    "delta share",
    "theta share",
    "alpha share",
    "beta share",
    "slowing",
    "main rhythm frequency",
    "theta synchrony",
    "alpha synchrony",
    "steadiness over time",
]


def target():
    return np.c_[np.load(REPO / "data/private/brain.npz")["F"].mean(2), Q["X"][:, QN.index("age now")]]


def one(a):
    enc, r = a
    X = np.load(REPO / f"data/size_{'untrained_' if enc else ''}chiku_t2_distill.npz")["X"].astype(float)
    T = target()
    O = np.full(T.shape, np.nan)
    for f in range(5):
        tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
        A, B = X[tr], X[te]
        C = T[tr].copy()
        cen = {}
        for h in "01":
            u, v = c[tr] == h, c[te] == h
            m = A[u].mean(0)
            A[u] -= m
            B[v] -= m
            cen[h] = np.nanmean(C[u], 0)
            C[u] -= cen[h]
        s = A.std(0) + 1e-6
        A, B = A / s, B / s
        V = np.linalg.svd(A, full_matrices=False)[2]
        A, B = A @ V.T, B @ V.T
        for j in range(T.shape[1]):
            ok = ~np.isnan(C[:, j])
            O[te, j] = RidgeCV(np.logspace(1, 6, 11)).fit(A[ok], C[ok, j]).predict(B)
    return enc, r, O


def kurt(i):
    x = np.load(S / "hosp.npy", mmap_mode="r")[i].astype(np.float32)
    return kurtosis(x, axis=-1).max(1)


if __name__ == "__main__":
    T = target()
    R = {0: [], 1: []}
    with ProcessPoolExecutor(6) as ex:
        k_ = ex.map(kurt, range(len(y)), chunksize=32)
        for e, r, O in ex.map(one, [(e, r) for e in (0, 1) for r in range(3)]):
            R[e].append(O)
        U = np.stack(list(k_))
    C = T.copy()
    for h in "01":
        C[c == h] -= np.nanmean(C[(c == h) & K], 0)
    g = np.random.default_rng(0)
    rows = []
    for j, n in enumerate(NM + ["age"]):
        ok = np.flatnonzero(K & ~np.isnan(C[:, j]))
        O = {e: np.mean([o[:, j] for o in R[e]], 0) for e in R}
        r2 = lambda i, e: 1 - ((C[i, j] - O[e][i]) ** 2).mean() / C[i, j].var()
        b = np.array([(r2(i, 0), r2(i, 1)) for i in (g.choice(ok, len(ok)) for _ in range(1000))])
        q = np.percentile(np.c_[b, b[:, 0] - b[:, 1]], (2.5, 97.5), 0)
        rows.append(
            dict(
                what=n,
                n=len(ok),
                pretrained=r2(ok, 0),
                lo=q[0, 0],
                hi=q[1, 0],
                untrained=r2(ok, 1),
                ulo=q[0, 1],
                uhi=q[1, 1],
                gain=r2(ok, 0) - r2(ok, 1),
                glo=q[0, 2],
                ghi=q[1, 2],
            )
        )
    D = pd.DataFrame(rows).round(3)
    D.to_csv(REPO / "results/learned.csv", index=False)
    print("R2 on held-out patients, hospital means removed")
    print(D.to_string(index=False))
    np.save(REPO / "data/private/kurtosis.npy", U)
    o = np.argsort(U, 1)
    pick = lambda s, j: np.take_along_axis(s, o[:, j], 1).mean(1)
    SC = np.stack(
        [sum(np.where((FO[r] == f)[:, None], OUT[r, f], 0).astype(float) for f in range(5)) for r in range(5)]
    )
    A = {
        "all 90": [s.mean(1) for s in SC],
        "15 calmest": [pick(s, slice(0, 15)) for s in SC],
        "15 sharpest": [pick(s, slice(75, 90)) for s in SC],
    }
    au_ = lambda s, i1, i0: np.mean(
        [ra(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[s[a], s[b]]) for a, b in zip(i1, i0)]
    )
    I1, I0 = [[np.flatnonzero(K & (c == h) & (y == v)) for h in "01"] for v in (1, 0)]
    b_ = [([g.choice(a, len(a)) for a in I1], [g.choice(a, len(a)) for a in I0]) for _ in range(400)]
    BS = {n: np.array([np.mean([au_(s, *b) for s in v]) for b in b_]) for n, v in A.items()}
    for n, v in A.items():
        d = BS[n] - BS["all 90"]
        print(
            f"{n:12} AUC {np.mean([au_(s, I1, I0) for s in v]):.3f} [{np.percentile(BS[n], 2.5):.3f}, {np.percentile(BS[n], 97.5):.3f}] change [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
        )
    d = BS["15 sharpest"] - BS["15 calmest"]
    print(
        f"sharpest - calmest [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] | median largest kurtosis calm {np.median(np.take_along_axis(U, o[:, :15], 1)):.2f} sharp {np.median(np.take_along_axis(U, o[:, 75:], 1)):.2f}"
    )
