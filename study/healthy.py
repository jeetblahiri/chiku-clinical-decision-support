"""Epilepsy, mimickers and healthy controls at MAX, EEG only (and with age and sex). python healthy.py"""

import warnings

warnings.filterwarnings("ignore")
from decision import *
from ridge_ import ridge
from sklearn.metrics import confusion_matrix, balanced_accuracy_score

H = REPO / "data/private/healthy"
ix = np.flatnonzero((c == "1") & K)
Z = np.load(H / "feat.npz")
PN = np.load(REPO / "data/panel.npz")
F0 = np.load(H / "feat_T0_max.npz")
assert (F0["ix"] == ix).all()
pid = np.array([str(p) for p in Q["pid"]])
po = {str(p): i for i, p in enumerate(PN["pid"])}
j = [po[pid[i]] for i in ix]
hp = pd.read_pickle(H / "files.pkl").drop_duplicates("pid").set_index("pid").loc[Z["pid"]]
nh = len(hp)
X = {
    "Chiku 2.5M": np.r_[np.load(H / "feat_S0_max.npz")["X"], Z["S0"]],
    "Chiku 122K": np.r_[F0["X"], Z["T0"]],
    "panel": np.r_[PN["panel"][j], Z["panel"]],
    "connectivity": np.r_[PN["lag"][j], Z["lag"]],
}
X = {k: v.astype(np.float64) for k, v in X.items()}
lab = np.r_[np.where(y[ix] == 1, 0, 1), np.full(nh, 2)]
NAME = ("epilepsy", "mimicker", "healthy")
age = np.r_[Q["X"][ix, 0], hp.age.to_numpy(float)]
fem = np.r_[Q["X"][ix, 1], (hp.sex == "F").to_numpy(float)]
n = len(lab)
AS = np.nan_to_num(np.c_[age, np.maximum(age - 30, 0), np.maximum(age - 50, 0), fem], nan=30.0)
FD = np.zeros((5, n), int)
for r in range(5):
    FD[r, : len(ix)] = FO[r][ix]
    g = np.random.default_rng(r)
    FD[r, len(ix) :] = g.permutation(np.arange(nh) % 5)


def rd(A, Y, tr, te, s):
    mu, sd, w, q = ridge(A[tr], Y[tr], np.zeros(len(tr)).astype(str), s)
    t = (A[tr] - mu) / sd @ w + q
    return ((A[te] - mu) / sd @ w + q - t.mean()) / t.std()


def two(A, Y, tr, te, s):
    v = np.zeros(len(tr))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=s).split(tr, lab[tr]):
        v[b] = rd(A, Y, tr[a], tr[b], s)
    return v, rd(A, Y, tr, te, s)


def bal(Y):
    u, k = np.unique(Y, return_inverse=True)
    return (len(Y) / len(u) / np.bincount(k))[k]


PAIR = {"epilepsy v mimicker": (0, 1), "epilepsy v healthy": (0, 2), "mimicker v healthy": (1, 2)}


def cell_(a):
    r, f, shuf = a
    L = lab.copy()
    o = {}
    if shuf:
        L = np.random.default_rng(r).permutation(L)
    tr, te = np.flatnonzero(FD[r] != f), np.flatnonzero(FD[r] == f)
    O = {}
    for k, A in X.items():
        for m in range(3):
            O[k, m] = two(A, (L == m).astype(int), tr, te, r)  # one against the other two
    for n_, ks in {
        "Chiku 2.5M": ["Chiku 2.5M"],
        "Chiku 122K": ["Chiku 122K"],
        "panel": ["panel", "connectivity"],
        "Chiku + panel": ["Chiku 122K", "panel", "connectivity"],
    }.items():
        A, B = (np.stack([O[k, m][q] for k in ks for m in range(3)], 1) for q in (0, 1))
        for nn, (P, T) in {
            n_: (A, B),
            n_ + " + age, sex": (np.c_[A, AS[tr] / AS.std(0)], np.c_[B, AS[te] / AS.std(0)]),
        }.items():
            m_ = LogisticRegression(C=0.1, max_iter=1000).fit(P, L[tr], sample_weight=bal(L[tr]))
            o[nn] = m_.predict_proba(T)
    m_ = LogisticRegression(C=1.0, max_iter=1000).fit(AS[tr] / AS.std(0), L[tr], sample_weight=bal(L[tr]))
    o["age, sex only"] = m_.predict_proba(AS[te] / AS.std(0))
    # epilepsy v mimicker with and without healthy people in training
    t1 = tr[L[tr] != 2]
    Y = (L == 0).astype(int)
    for nn, t in (("patients only", t1), ("patients + healthy", tr)):
        o["train: " + nn] = np.stack([sum(rd(X[k], Y, t, te, r) for k in ("Chiku 122K", "panel"))] * 3, 1)
    return r, te, o


def pr(P, a, b):
    return np.log(P[:, a] + 1e-9) - np.log(P[:, b] + 1e-9)


def wboot():
    g = np.random.default_rng(0)
    w = np.ones((1001, n))
    for m in range(3):
        q = np.flatnonzero(lab == m)
        w[1:, q] = g.multinomial(len(q), np.full(len(q), 1 / len(q)), 1000)
    return w


def auc_(R, k, S_, pos, m):
    return np.mean([aucs(S_(R[k][r])[m], pos[m].astype(int), WB[:, m]) for r in range(len(R[k]))], 0)


ci = lambda v: f"{v[0]:.3f} [{np.quantile(v[1:], .025):.3f},{np.quantile(v[1:], .975):.3f}]"
if __name__ == "__main__":
    import time

    t = time.time()
    WB = wboot()
    R, RS = {}, {}
    with ProcessPoolExecutor(8) as ex:
        for (r, te, o), sh in zip(
            ex.map(
                cell_,
                J := [(r, f, s) for s in (False, True) for r in range(5 if not s else 2) for f in range(5)],
            ),
            [q[2] for q in J],
        ):
            D_ = RS if sh else R
            for k, v in o.items():
                D_.setdefault(k, np.zeros((2 if sh else 5, n, 3)))[r, te] = v
    pickle.dump((R, lab, age, fem, ix), open(H / "scores.pkl", "wb"))
    al = np.arange(n)
    print(
        "epilepsy, mimicker, healthy:",
        np.bincount(lab),
        "| median age",
        [round(np.nanmedian(age[lab == m]), 1) for m in range(3)],
        "| female",
        [round(np.nanmean(fem[lab == m]), 2) for m in range(3)],
    )
    print("\nAUC by pair, three-way macro AUC, balanced accuracy (chance .333)")
    for k in [q for q in R if not q.startswith("train")]:
        v = {
            p: auc_(R, k, lambda P: pr(P, a, b), lab == a, np.flatnonzero(np.isin(lab, (a, b))))
            for p, (a, b) in PAIR.items()
        }
        rest = auc_(R, k, lambda P: pr(np.c_[P[:, 0], P[:, 1] + P[:, 2]], 0, 1), lab == 0, al)
        sick = auc_(R, k, lambda P: -pr(np.c_[P[:, 2], P[:, 0] + P[:, 1]], 0, 1), lab != 2, al)
        mac = np.mean([auc_(R, k, lambda P: P[:, m], lab == m, al) for m in range(3)], 0)
        ba = np.mean([balanced_accuracy_score(lab, P.argmax(1)) for P in R[k]])
        print(
            f"{k:26}"
            + " | ".join(f"{p} {ci(q)}" for p, q in v.items())
            + f"\n{'':26}epilepsy v rest {ci(rest)} | patient v healthy {ci(sick)} | macro {ci(mac)} | balanced accuracy {ba:.3f}"
        )
    for k in ("Chiku + panel", "Chiku + panel + age, sex"):
        print(f"\n{k}: rows = true, columns = called", *NAME)
        print(np.mean([confusion_matrix(lab, P.argmax(1), normalize="true") for P in R[k]], 0).round(2))
    print(
        "\nshuffled labels:",
        {
            k: round(
                np.mean(
                    [
                        np.mean([ra(lab_ == m, P[:, m]) for m in range(3)])
                        for r, P in enumerate(RS[k])
                        for lab_ in [np.random.default_rng(r).permutation(lab)]
                    ]
                ),
                3,
            )
            for k in ("Chiku + panel", "panel")
        },
    )
    e = np.flatnonzero(lab != 2)
    a, b = (
        auc_(R, "train: " + q, lambda P: P[:, 0], lab == 0, e)
        for q in ("patients + healthy", "patients only")
    )
    d = a - b
    print(
        f"\nepilepsy v mimicker, healthy added to training {a[0]:.3f} v {b[0]:.3f}  {d[0]:+.3f} [{np.quantile(d[1:], .025):+.3f},{np.quantile(d[1:], .975):+.3f}]"
    )
    print(round(time.time() - t), "s")
