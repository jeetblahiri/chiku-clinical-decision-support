"""Do trees read the blanks? Blanks filled with other patients' answers (5 draws averaged). Also fine-tuned Chiku. python decision_trees.py"""

from decision import *
from sklearn.ensemble import HistGradientBoostingClassifier as GB

T4 = [np.load(REPO / f"data/M4_S0_pub_0_p{r}.npz")["P"] for r in range(5)]
mk = lambda r: GB(
    max_iter=120,
    learning_rate=0.04,
    max_leaf_nodes=6,
    min_samples_leaf=25,
    l2_regularization=5,
    random_state=r,
)


def drawn(X, tr, g):
    F = X.copy()
    for h in "01":
        i, p = np.flatnonzero(c == h), tr[c[tr] == h]
        for j in range(X.shape[1]):
            b = i[np.isnan(X[i, j])]
            v = X[p, j]
            v = v[~np.isnan(v)]
            F[b, j] = g.choice(v, len(b)) if len(v) else 0
    return F


def trees(X, tr, te, r, draw, n=5):
    T, t = np.zeros(len(tr)), np.zeros(len(te))
    g = np.random.default_rng(r)
    for k in range(n if draw else 1):
        A, B = imp(drawn(X, tr, g) if draw else X, tr, te)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=r + k).split(tr, cell(tr, y)):
            T[b] += (
                mk(r + k)
                .fit(A[a], y[tr[a]], sample_weight=balance(c[tr[a]], y[tr[a]]))
                .decision_function(A[b])
            )
        t += mk(r + k).fit(A, y[tr], sample_weight=balance(c[tr], y[tr])).decision_function(B)
    return T / T.std(), t / T.std()


def job3(a):
    r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"]
    e = eeg(r, f, tr, te)
    e1 = eeg(r, f, tr, te, 1)
    g = np.random.default_rng(99 * r + f)
    N = np.where(np.isnan(X), np.nan, g.normal(size=X.shape))
    o = {}
    o["noise answers, trees, mean fill"] = trees(N, tr, te, r, False)[1]
    o["noise answers, trees, drawn fill"] = trees(N, tr, te, r, True, 2)[1]
    q = trees(X, tr, te, r, True)
    o["trees drawn: questions"] = q[1]
    for n, P in (
        ("trees drawn: + Chiku + panel", [e[:2], e[2:]]),
        ("trees drawn: + Chiku", [e[:2]]),
        ("trees drawn: + Chiku 10 s", [e1[:2]]),
    ):
        o[n] = stack([q] + P, y, tr, te)[1]
    l = questions(X, y, tr, te, r)
    e = eeg(r, f, tr, te, 90, LARGE)
    s, _, w = stack([l[:2], e[:2], e[2:]], y, tr, te)
    z = lambda v: sum(np.where(c[te] == h, (v - v[c[te] == h].mean()) / v[c[te] == h].std(), 0) for h in "01")
    o["linear: + fine-tuned Chiku + panel"] = w[0] * z(l[1]) + w[1] * z(T4[r][te]) + w[2] * z(e[3])
    o["linear: + frozen Chiku + panel (same scaling)"] = w[0] * z(l[1]) + w[1] * z(e[1]) + w[2] * z(e[3])
    return r, te, o


if __name__ == "__main__":
    R = {}
    with ProcessPoolExecutor(8) as ex:
        for r, te, o in ex.map(job3, [(r, f) for r in range(5) for f in range(5)]):
            for k, v in o.items():
                R.setdefault(k, np.zeros((5, len(y))))[r, te] = v
    R["linear: questions + Chiku + panel"] = pickle.load(open(REPO / "data/private/decision.pkl", "rb"))[0][
        "questions + Chiku + panel"
    ]
    for k in R:
        b = {h: bt(R, k, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        print(
            f"{k:46} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{np.quantile(m[1:], .025):.3f}, {np.quantile(m[1:], .975):.3f}]"
        )
    diff(R, "trees drawn: + Chiku + panel", "trees drawn: questions", "trees: + EEG v questions")
    diff(R, "trees drawn: + Chiku 10 s", "trees drawn: questions", "trees: + 10 s EEG v questions")
    pickle.dump(R, open(REPO / "data/private/decision_trees.pkl", "wb"))
