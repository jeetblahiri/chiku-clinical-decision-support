"""Ways the result could be false. python decision_checks.py"""

from decision import *
import re as re_
from sklearn.ensemble import HistGradientBoostingClassifier as GB

DR = (
    pd.concat(
        [
            pd.read_csv(REPO / f"data/{f}.csv", keep_default_na=False)[["pid", "status"]]
            for f in ("drugs", "lock2")
        ]
    )
    .set_index("pid")
    .status.reindex(Q["pid"])
    .fillna("unclear")
    .to_numpy()
)
CONC = [
    "mood or behaviour",
    "mood illness or addiction",
    "warning feeling before",
    "confused or drowsy after",
    "stares or stops",
]


def job2(a):
    r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"]
    e = eeg(r, f, tr, te)
    st = lambda q: stack([q[:2], e[:2], e[2:]], y, tr, te)[1]
    o = {}
    q0 = questions(X, y, tr, te, r)
    o["reference"] = st(q0)
    g = np.random.default_rng(r * 10 + f)
    XR = np.where(np.isnan(X), np.nan, 1.0)
    M = np.where(np.isnan(X), np.nan, g.normal(size=X.shape))
    q = questions(M, y, tr, te, r)
    o["answers replaced by noise, blanks kept"] = q[1]
    k = [i for i, n in enumerate(QN) if n not in CONC]
    o["without items a clinician might infer"] = st(questions(X[:, k], y, tr, te, r))
    k = [i for i, n in enumerate(QN) if n not in ("age now", "age at first episode")]
    o["without age"] = st(questions(X[:, k], y, tr, te, r))

    XF = X.copy()
    for h in "01":
        i, p = np.flatnonzero(c == h), tr[c[tr] == h]
        for j in range(X.shape[1]):
            b = i[np.isnan(X[i, j])]
            v = X[p, j]
            v = v[~np.isnan(v)]
            XF[b, j] = g.choice(v, len(b)) if len(v) else 0
    o["blanks filled with another patient's answer"] = st(questions(XF, y, tr, te, r))
    A, B = imp(X, tr, te)
    T = np.zeros(len(tr))
    mk = lambda: GB(
        max_iter=120,
        learning_rate=0.04,
        max_leaf_nodes=6,
        min_samples_leaf=25,
        l2_regularization=5,
        random_state=r,
    )
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=r).split(tr, cell(tr, y)):
        T[b_] = (
            mk().fit(A[a_], y[tr[a_]], sample_weight=balance(c[tr[a_]], y[tr[a_]])).decision_function(A[b_])
        )
    t = mk().fit(A, y[tr], sample_weight=balance(c[tr], y[tr])).decision_function(B)
    o["boosted trees instead of a linear score"] = st((T / T.std(), t / T.std()))
    o["trees, questions only"] = t
    for h in "01":  # whole tool trained in the other hospital
        t, u = tr[c[tr] != h], te[c[te] == h]
        q = questions(X, y, t, u, r)
        z = np.flatnonzero(c[tr] != h), np.flatnonzero(c[te] == h)
        o.setdefault("tool trained on the other hospital only*", np.zeros(len(te)))[z[1]] = stack(
            [q[:2], (e[0][z[0]], e[1][z[1]]), (e[2][z[0]], e[3][z[1]])], y, t, u
        )[1]
    return r, te, o


if __name__ == "__main__":
    R = {}
    with ProcessPoolExecutor(8) as ex:
        for r, te, o in ex.map(job2, [(r, f) for r in range(5) for f in range(5)]):
            for k, v in o.items():
                R.setdefault(k, np.zeros((5, len(y))))[r, te] = v
    for k in R:
        b = {h: bt(R, k, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        print(
            f"{k:46} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{np.quantile(m[1:], .025):.3f}, {np.quantile(m[1:], .975):.3f}]"
        )
    D0 = pickle.load(open(REPO / "data/private/decision.pkl", "rb"))[0]
    nb = np.isnan(Q["X"]).sum(1)
    f_ = lambda v, m: [
        round(np.mean([ra(y[i], s[i]) for s in v]), 3)
        for i in [np.flatnonzero(K & m & (c == h)) for h in "01"]
    ]
    free = DR == "free"
    print("\nsubgroups [IHBAS, MAX]            n epi/mim, questions | EEG | all")
    for n, m in (
        (
            "time, age, symptoms all known",
            ~np.isnan(np.delete(Q["X"], QN.index("episodes per month"), 1)).any(1),
        ),
        ("drug-free mimickers v all epilepsy", free | (y == 1)),
        ("drug-free both", free),
        ("age 15-50", (Q["X"][:, 0] >= 15) & (Q["X"][:, 0] <= 50)),
        ("first episode within a year", Q["X"][:, QN.index("years since first episode")] <= np.log(13)),
    ):
        print(
            f"{n:36}",
            [
                (int((K & m & (c == h) & (y == 1)).sum()), int((K & m & (c == h) & (y == 0)).sum()))
                for h in "01"
            ],
            f_(D0["questions"], m),
            f_(D0["Chiku + panel"], m),
            f_(D0["questions + Chiku + panel"], m),
        )
    ty, dx = Q["type"], Q["dx"]
    G = {
        "PNES or dissociative": r"PNE|DISSOC|PSYCHOG|CONVERS|PANIC",
        "syncope": r"SYNC|VASOV|CARDIO",
        "TIA or metabolic": r"TIA|METAB",
    }
    for n, p in G.items():
        m = np.array([bool(re_.search(p, t)) for t in ty]) & (y == 0)
        print(
            f"epilepsy v {n:24}",
            [int((K & m & (c == h)).sum()) for h in "01"],
            *[
                [
                    round(np.mean([ra(y[i], s[i]) for s in D0[k]]), 3) if (y[i] == 0).sum() >= 8 else None
                    for i in [np.flatnonzero(K & (m | (y == 1)) & (c == h)) for h in "01"]
                ]
                for k in ("questions", "Chiku + panel", "questions + Chiku + panel")
            ],
        )
