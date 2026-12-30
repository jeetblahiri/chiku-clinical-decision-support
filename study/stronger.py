"""Questions and EEG scores in one model, four model kinds, plain average. python stronger.py -> data/private/stronger.pkl, results/stronger.csv"""

from decision import *
from sklearn.preprocessing import SplineTransformer
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier as GB

I2 = pickle.load(open(REPO / "data/private/inner23.pkl", "rb"))
SZ = ("t3_distill", "s_muon", "s_adamw", "m_muon")
DRAWS = 5


def parts_eeg(r, f, tr, te):
    """[train inner scores, test scores] for the EEG parts, on the scale of the training scores"""
    q = np.flatnonzero(FO[r] != f), np.flatnonzero(FO[r] == f)
    A, B, N = [], [], []

    def add(n, L):
        u, v = np.zeros(len(y)), np.zeros(len(y))
        for i, o in L:
            u[q[0]] += i / i.std()
            v[q[1]] += o / i.std()
        s = u[tr].std()
        A.append(u[tr] / s)
        B.append(v[te] / s)
        N.append(n)

    add("Chiku 2.5M", [IN["size:chiku_s_muon", r, f]])
    add("Chiku 122K", [IN["size:chiku_t3_distill", r, f]])
    add("other Chiku sizes", [IN[f"size:chiku_{k}", r, f] for k in SZ[2:]])
    add("panel", [IN["panel", r, f]])
    add("connectivity", [IN["lag", r, f]])
    add("SME", [I2["SME", r, f]])
    add("band power", [I2["band power", r, f]])
    return np.stack(A, 1), np.stack(B, 1), N


def cent(A, B, tr, te):
    A, B = A.copy(), B.copy()
    for h in "01":
        m = A[c[tr] == h].mean(0)
        A[c[tr] == h] -= m
        B[c[te] == h] -= m
    s = A.std(0) + 1e-6
    return A / s, B / s


def hot(X, tr, te, g):
    """blanks <- answers of random training patients of the same hospital, diagnosis ignored"""
    A, B = X[tr].copy(), X[te].copy()
    for h in "01":
        for j in range(X.shape[1]):
            v = X[tr][c[tr] == h, j]
            v = v[~np.isnan(v)]
            v = v if len(v) else np.zeros(1)
            for M, i in ((A, tr), (B, te)):
                k = np.flatnonzero((c[i] == h) & np.isnan(M[:, j]))
                M[k, j] = g.choice(v, len(k))
    return cent(A, B, tr, te)


NUM = [0, 2, 3, 4, 6]


def curves(X, E, Et, tr, te):
    """answers + smooth curves of the numeric ones + all products (questions x questions, questions x EEG), blanks at the mean = 0"""
    A, B = imp(X, tr, te)
    P, Q_ = np.c_[A, E], np.c_[B, Et]
    sp = SplineTransformer(4, degree=3, knots="quantile", include_bias=False).fit(A[:, NUM])
    iu = np.triu_indices(P.shape[1], 1)
    f = lambda M, N: (
        sp.transform(np.clip(N[:, NUM], A[:, NUM].min(0), A[:, NUM].max(0))),
        M[:, iu[0]] * M[:, iu[1]],
    )
    (s1, p1), (s2, p2) = f(P, A), f(Q_, B)
    m, d = np.r_[s1.mean(0), p1.mean(0)], np.r_[s1.std(0), p1.std(0)] + 1e-3
    w = np.r_[np.full(s1.shape[1], 0.5), np.full(p1.shape[1], 0.15)]
    g = lambda s, p: np.clip((np.c_[s, p] - m) / d, -4, 4) * w
    return np.c_[P, g(s1, p1)], np.c_[Q_, g(s2, p2)]


def fitp(kind, X, E, Et, Y, tr, te, seed):
    w = balance(c[tr], Y[tr])
    if kind == "linear":
        A, B = imp(X, tr, te)
        return lr(np.c_[A, E], Y[tr], c[tr], 0.03).decision_function(np.c_[B, Et])
    if kind == "curves and products":
        A, B = curves(X, E, Et, tr, te)
        return lr(A, Y[tr], c[tr], 0.003).decision_function(B)
    s = np.zeros(len(te))
    for k in range(DRAWS):
        g = np.random.default_rng(1000 * seed + k)
        A, B = hot(X, tr, te, g)
        A, B = np.c_[A, E], np.c_[B, Et]
        if kind == "kernel":
            s += SVC(C=0.5, gamma=0.3 / A.shape[1]).fit(A, Y[tr], sample_weight=w).decision_function(B)
        else:
            q = (
                GB(
                    max_iter=120,
                    learning_rate=0.05,
                    max_leaf_nodes=6,
                    min_samples_leaf=15,
                    l2_regularization=5,
                    max_features=0.3,
                    random_state=k,
                )
                .fit(A, Y[tr], sample_weight=w)
                .predict_proba(B)[:, 1]
            )
            u = (
                ExtraTreesClassifier(200, min_samples_leaf=4, max_features=0.3, random_state=k)
                .fit(A, Y[tr], sample_weight=w)
                .predict_proba(B)[:, 1]
            )
            lo = lambda p: np.log(np.clip(p, 0.01, 0.99) / np.clip(1 - p, 0.01, 0.99))
            s += lo(q) / 1.5 + lo(u)
    return s / DRAWS


KD = ("linear", "curves and products", "kernel", "trees")


def z(v, i):
    return sum(np.where(c[i] == h, (v - v[c[i] == h].mean()) / v[c[i] == h].std(), 0) for h in "01")


def jobs(a):
    r, f, arm = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"]
    Y = y
    A, B, N = parts_eeg(r, f, tr, te)
    if arm == "noise":
        X = np.where(np.isnan(X), np.nan, np.random.default_rng(r * 10 + f).normal(size=X.shape))
        A = B = None
    if arm == "questions":
        A = B = None
    if arm == "shuffled":
        Y = y.copy()
        g = np.random.default_rng(100 * r + f)
        for h in "01":
            i = np.flatnonzero(c == h)
            Y[i] = y[g.permutation(i)]
        A = B = None
    if arm == "Chiku + panel":
        j = [0, 3, 4]
        A, B = A[:, j], B[:, j]
    E, Et = cent(A, B, tr, te) if A is not None else (np.zeros((len(tr), 0)), np.zeros((len(te), 0)))
    o, inn = {}, {}
    for k in KD:
        o[k] = z(fitp(k, X, E, Et, Y, tr, te, r * 5 + f), te)
    o["average of four"] = np.mean([o[k] for k in KD], 0)
    if arm == "all EEG":  # secondary: pick by inner folds
        s = {k: np.zeros(len(tr)) for k in KD}
        for a_, b_ in StratifiedKFold(3, shuffle=True, random_state=r).split(tr, cell(tr, Y)):
            for k in KD:
                e1, e2 = cent(A[a_], A[b_], tr[a_], tr[b_])
                s[k][b_] = z(fitp(k, X, e1, e2, Y, tr[a_], tr[b_], r), tr[b_])
        b = max(KD, key=lambda k: au(Y[tr], s[k], c[tr]))
        o["picked on inner folds"] = o[b]
    return arm, r, te, o


if __name__ == "__main__":
    import sys, time

    t = time.time()
    R = {}
    ARMS = (
        ("all EEG", "Chiku + panel", "questions", "noise", "shuffled") if len(sys.argv) < 2 else sys.argv[1:]
    )
    parts_ = 1 if "quick" in ARMS else 5
    ARMS = [a for a in ARMS if a != "quick"]
    with ProcessPoolExecutor(9) as ex:
        for arm, r, te, o in ex.map(jobs, [(r, f, a) for a in ARMS for r in range(parts_) for f in range(5)]):
            for k, v in o.items():
                R.setdefault((arm, k), np.zeros((parts_, len(y))))[r, te] = v
    pickle.dump(R, open(REPO / f"data/private/stronger{'_quick' if parts_ == 1 else ''}.pkl", "wb"))
    T = []
    for k in R:
        b = {h: bt(R, k, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        lo, hi = np.quantile(m[1:], [0.025, 0.975])
        T.append(dict(arm=k[0], model=k[1], IHBAS=b["0"][0], MAX=b["1"][0], mean=m[0], lo=lo, hi=hi))
        print(
            f"{k[0]:15}{k[1]:24} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{lo:.3f}, {hi:.3f}]"
        )
    if parts_ == 5:
        pd.DataFrame(T).to_csv(REPO / "results/stronger.csv", index=False)
        D0 = pickle.load(open(REPO / "data/private/decision.pkl", "rb"))[0]
        R["ref"] = D0["questions + Chiku + panel"]
        diff(R, ("all EEG", "average of four"), "ref", "PRIMARY: average of four, all EEG v ")
        diff(R, ("Chiku + panel", "average of four"), "ref", "average of four, Chiku + panel v ")
        diff(
            R,
            ("all EEG", "average of four"),
            ("questions", "average of four"),
            "EEG gain over questions, average of four",
        )
    print(round(time.time() - t), "s")
