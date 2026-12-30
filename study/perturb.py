"""Results of the GPU run. python perturb.py -> results/perturb.txt|csv, sites.csv"""

from decision import *

z = np.load(REPO / "data/private/perturb_out.npz")
N = list(z["names"])
R = z["R"].astype(float)
g = np.random.default_rng(0)
I1, I0 = [[np.flatnonzero(K & (c == h) & (y == v)) for h in "01"] for v in (1, 0)]


def auc(s, a, b):
    from scipy.stats import rankdata

    r = rankdata(np.r_[s[a], s[b]])
    return (r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b)


def au_(S_, i1, i0):
    return np.mean([[auc(s, a, b) for a, b in zip(i1, i0)] for s in S_])


B = [([g.choice(a, len(a)) for a in I1], [g.choice(a, len(a)) for a in I0]) for _ in range(300)]
from concurrent.futures import ProcessPoolExecutor


def boot(j):
    return au_(R[j], I1, I0), np.array([au_(R[j], *b) for b in B])


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        A = list(ex.map(boot, range(len(N))))
    k = np.flatnonzero(K)
    base = R[0][:, k]
    within = np.sqrt(
        np.mean([base[:, (c[k] == h) & (y[k] == v)].var(1).mean() for h in "01" for v in (0, 1)])
    )
    O = []
    for j, n in enumerate(N):
        d = ((R[j][:, k] - base) / within).mean(0)
        m = [d[g.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        q = np.percentile(A[j][1], (2.5, 97.5))
        e = np.percentile(A[j][1] - A[0][1], (2.5, 97.5))
        O.append(
            dict(
                change=n,
                auc=A[j][0],
                lo=q[0],
                hi=q[1],
                dauc=A[j][0] - A[0][0],
                dlo=e[0],
                dhi=e[1],
                shift=d.mean(),
                slo=np.percentile(m, 2.5),
                shi=np.percentile(m, 97.5),
                rises=(d > 0).mean(),
                agree=np.mean([np.corrcoef(R[j][r][k], base[r])[0, 1] for r in range(5)]),
            )
        )
    D = pd.DataFrame(O).round(3)
    D.to_csv(REPO / "results/perturb.csv", index=False)
    print("score shift in SDs of patients of one group; ten windows per patient")
    print(D.to_string(index=False))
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
    T = (z["Sm"] + z["Sx"]).astype(float).mean(0) / within
    df = lambda i1, i0: np.mean([T[a].mean(0) - T[b].mean(0) for a, b in zip(i1, i0)], 0)
    e = df(I1, I0)
    b = np.array([df(*q) for q in B])
    lo, hi = np.percentile(b, (2.5, 97.5), 0)
    s1 = (
        np.array([auc(T[:, j], np.concatenate([a]), b_) for j in range(19) for a, b_ in zip(I1, I0)])
        .reshape(19, 2)
        .mean(1)
    )
    H = pd.DataFrame(dict(site=CH, share=e, lo=lo, hi=hi, percent=100 * e / e.sum(), site_auc=s1)).round(3)
    H.to_csv(REPO / "results/sites.csv", index=False)
    print(
        "\nhow much of the gap between epilepsy and mimickers each site carries (sums to",
        round(e.sum(), 2),
        "SD)",
    )
    print(H.sort_values("percent", ascending=False).to_string(index=False))
    L, Rr = [0, 2, 3, 7, 8, 12, 13, 17], [1, 6, 5, 11, 10, 16, 15, 18]
    print(
        "left %",
        H.percent[L].sum().round(1),
        "right %",
        H.percent[Rr].sum().round(1),
        "midline %",
        H.percent[[4, 9, 14]].sum().round(1),
    )
    print(
        "average part %",
        round(
            100
            * np.mean(
                [
                    z["Sm"][:, a].mean((0)).sum(-1).mean() - z["Sm"][:, b].mean((0)).sum(-1).mean()
                    for a, b in zip(I1, I0)
                ]
            )
            / within
            / e.sum(),
            1,
        ),
    )
