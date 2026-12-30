"""Numbers of the final paper, from the tool's own held-out scores. python paper_numbers.py -> results/paper_numbers.txt, data/private/paper_boot.pkl"""

from decision import *
from scipy.stats import rankdata

z = np.load(REPO / "data/private/prototype_cv.npz")
S_, P_, A_ = pickle.load(open(REPO / "data/private/clinic.pkl", "rb"))
R0 = (
    pickle.load(open(REPO / "data/private/panel10.pkl", "rb"))
    if (REPO / "data/private/panel10.pkl").exists()
    else {}
)
ied = (
    pd.read_csv(REPO / "data/lock.csv", keep_default_na=False)
    .set_index("pid")
    .ied.reindex(Q["pid"])
    .fillna("")
    .to_numpy()
)
free = (
    pd.concat(
        [
            pd.read_csv(REPO / f"data/{q}.csv", keep_default_na=False)[["pid", "status"]]
            for q in ("drugs", "lock2")
        ]
    )
    .set_index("pid")
    .status.reindex(Q["pid"])
    .to_numpy()
)
CM = pickle.load(open(REPO / "data/private/complete.pkl", "rb"))[1]
WSo = OUT
ch = lambda k: np.stack(
    [sum(np.where(FO[r] == f, WSo[r, f][:, :k].astype(float).mean(1), 0) for f in range(5)) for r in range(5)]
)
T = {
    "tool, whole recording": z["full_score"],
    "tool, 10 s": z["quick_score"],
    "8 answers only": S_["8 questions"],
    "Chiku alone, 10 s": ch(1),
    "Chiku alone, whole": pickle.load(open(REPO / "data/private/ablate.pkl", "rb"))[
        "EEG part alone", "Chiku 122K"
    ],
}


def auc(s, a, b):
    r = rankdata(np.r_[s[a], s[b]])
    return (r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b)


def curve(e, m, n=1000, seed=0):
    g = np.random.default_rng(seed)
    I = [(np.flatnonzero(e & (c == h)), np.flatnonzero(m & (c == h))) for h in "01"]
    D = [
        [(a[g.integers(0, len(a), len(a))], b[g.integers(0, len(b), len(b))]) for a, b in I] for _ in range(n)
    ]
    return {
        k: np.array([[np.mean([auc(s, *p) for s in v]) for p in J] for J in [I] + D]) for k, v in T.items()
    }


def show(t, B, base=None):
    print(f"\n{t}")
    for k, v in B.items():
        m = v.mean(1)
        q = np.percentile(v[1:], (2.5, 97.5), 0)
        print(
            f"  {k:24} IHBAS {v[0, 0]:.3f} [{q[0, 0]:.3f}, {q[1, 0]:.3f}] MAX {v[0, 1]:.3f} [{q[0, 1]:.3f}, {q[1, 1]:.3f}] both {m[0]:.3f} [{np.percentile(m[1:], 2.5):.3f}, {np.percentile(m[1:], 97.5):.3f}]"
        )
    for a, b in (
        ("tool, whole recording", "8 answers only"),
        ("tool, 10 s", "8 answers only"),
        ("tool, whole recording", "tool, 10 s"),
    ):
        d = (B[a] - B[b]).mean(1)
        print(
            f"    {a} - {b}: {d[0]:+.3f} [{np.percentile(d[1:], 2.5):+.3f}, {np.percentile(d[1:], 97.5):+.3f}]"
        )


def job(a):
    return a[0], curve(a[1], a[2])


if __name__ == "__main__":
    e, m = (y == 1) & K, (y == 0) & K
    J = {
        "all patients": (e, m),
        "all 8 answered": (e & CM, m & CM),
        "drug-free both": (e & (free == "free"), m & (free == "free")),
        "epilepsy WITHOUT reported discharges v all mimickers": (e & (ied == "no"), m),
        "epilepsy WITH reported discharges v all mimickers": (e & (ied == "yes"), m),
    }
    with ProcessPoolExecutor(5) as ex:
        B = dict(ex.map(job, [(k, *v) for k, v in J.items()]))
    for k, v in B.items():
        print(
            "\n",
            k,
            "n by hospital",
            [(int((J[k][0] & (c == h)).sum()), int((J[k][1] & (c == h)).sum())) for h in "01"],
            end="",
        )
        show(k, v)
    pickle.dump(B, open(REPO / "data/private/paper_boot.pkl", "wb"))
    X = Q["X"]
    j = lambda n: X[:, QN.index(n)]
    print("\nCOHORT", pd.Series(ied[K]).value_counts().to_dict(), pd.Series(free[K]).value_counts().to_dict())
    for h, n in (("0", "IHBAS"), ("1", "MAX")):
        for v, t in ((1, "epilepsy"), (0, "mimicker")):
            i = K & (c == h) & (y == v)
            a = j("age now")[i]
            print(
                f"  {n} {t} n {i.sum()} age median {np.nanmedian(a):.0f} IQR {np.nanpercentile(a, 25):.0f}-{np.nanpercentile(a, 75):.0f} known {np.isfinite(a).sum()} | female {np.nansum(j('female')[i]):.0f}/{np.isfinite(j('female')[i]).sum()} | discharges reported {(ied[i] == 'yes').sum()}/{np.isin(ied[i], ['yes', 'no']).sum()} | complete {CM[i].sum()} | free {(free[i] == 'free').sum()}"
            )
