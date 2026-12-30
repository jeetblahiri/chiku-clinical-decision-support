"""Questions + Chiku. python decision.py -> results/decision.csv, data/private/decision.pkl"""

import warnings

warnings.filterwarnings("ignore")
import pickle
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as ra
from site_eval import *
from ridge_ import balance

Q = pickle.load(open(REPO / "data/private/questions.pkl", "rb"))
QN = Q["names"]
WS = np.load(S / "ws_T0.npz")
OUT, INN = WS["outer"], WS["inner"]
WL = np.load(S / "ws_S0.npz")
LARGE = WL["inner"], WL["outer"]
IN = pickle.load(open(REPO / "results/final_fix_inner.pkl", "rb"))
CS = (0.003, 0.01, 0.03, 0.1, 0.3)


def cell(i, Y):
    return np.char.add(c[i], Y[i].astype(str))


def imp(X, tr, te):
    """blanks -> training mean of the same hospital; then standardise"""
    A, B = X[tr].copy(), X[te].copy()
    g = np.nanmean(A, 0)
    g = np.where(np.isnan(g), 0, g)
    for h in "01":
        m = np.nanmean(A[c[tr] == h], 0) if (c[tr] == h).any() else g
        m = np.where(np.isnan(m), g, m)
        for M, i in ((A, tr), (B, te)):
            k = c[i] == h
            M[k] = np.where(np.isnan(M[k]), m, M[k])
    for h in "01":  # centre each hospital, so hospital is not a feature
        m = A[c[tr] == h].mean(0) if (c[tr] == h).any() else A.mean(0)
        A[c[tr] == h] -= m
        B[c[te] == h] -= m
    s = A.std(0) + 1e-6
    return np.clip(A / s, -4, 4), np.clip(B / s, -4, 4)


def lr(A, Y, k, C):
    return LogisticRegression(C=C, max_iter=1000).fit(A, Y, sample_weight=balance(k, Y))


def au(Y, s, k):
    return np.mean([ra(Y[k == h], s[k == h]) for h in np.unique(k)])


def questions(X, Y, tr, te, r, cs=CS):
    """-> inner out-of-fold score of training patients, score of test patients (both on the training scale)"""
    T = {C: np.zeros(len(tr)) for C in cs}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(tr, cell(tr, Y)):
        A, B = imp(X, tr[a], tr[b])
        for C in cs:
            T[C][b] = lr(A, Y[tr[a]], c[tr[a]], C).decision_function(B)
    C = max(cs, key=lambda k: au(Y[tr], T[k], c[tr]))
    A, B = imp(X, tr, te)
    m = lr(A, Y[tr], c[tr], C)
    s = T[C].std()
    return T[C] / s, m.decision_function(B) / s, m.coef_[0]


def eeg(r, f, tr, te, k=90, W=None):
    """Chiku 122K (or W, the 2.5M one) from the first k windows and the background panel: inner scores for training, outer for test"""
    I_, O_ = W or (INN, OUT)
    a, b = I_[r, f][tr, :k].astype(float).mean(1), O_[r, f][te, :k].astype(float).mean(1)
    q = np.flatnonzero(FO[r] != f), np.flatnonzero(FO[r] == f)
    u, v = [np.zeros(len(y)) for _ in "ab"]
    for n in ("panel", "lag"):
        i, o = IN[n, r, f]
        u[q[0]] += i / i.std() / 2
        v[q[1]] += o / i.std() / 2
    return a / a.std(), b / a.std(), u[tr] / u[tr].std(), v[te] / u[tr].std()


def stack(P, Y, tr, te):
    A, B = np.stack([p[0] for p in P], 1), np.stack([p[1] for p in P], 1)
    for h in "01":
        m = A[c[tr] == h].mean(0) if (c[tr] == h).any() else 0
        A[c[tr] == h] -= m
        B[c[te] == h] -= m
    m = lr(A, Y[tr], c[tr], 1.0)
    s = A @ m.coef_[0]
    return s / s.std(), B @ m.coef_[0] / s.std(), m.coef_[0]


def job(a):
    r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"]
    o = {}
    w = {}
    cu = {}
    q = questions(X, y, tr, te, r)
    o["questions"] = q[1]
    w["q"] = q[2]
    e = {k: eeg(r, f, tr, te, k) for k in (1, 3, 10, 90)}
    o["Chiku"], o["panel"] = e[90][1], e[90][3]
    for n, P in {
        "Chiku + panel": [e[90][:2], e[90][2:]],
        "questions + Chiku": [q, e[90][:2]],
        "questions + Chiku + panel": [q, e[90][:2], e[90][2:]],
        "questions + panel": [q, e[90][2:]],
        "questions + Chiku 10 s": [q, e[1][:2]],
        "questions + Chiku 30 s": [q, e[3][:2]],
        "questions + Chiku 100 s": [q, e[10][:2]],
    }.items():
        s = stack([p[:2] for p in P], y, tr, te)
        o[n] = s[1]
        cu[n] = s[0]
        w[n] = s[2]
    o["Chiku 10 s"] = e[1][1]
    xs = np.column_stack([X, Q["scan"]])
    qs = questions(xs, y, tr, te, r)
    o["questions + scan"] = qs[1]
    o["questions + scan + Chiku + panel"] = stack([qs[:2], e[90][:2], e[90][2:]], y, tr, te)[1]
    sy = [i for i, n in enumerate(QN) if i > 6]
    ti = [i for i in range(7)]
    o["time and age questions"] = questions(X[:, ti], y, tr, te, r)[1]
    o["symptom questions"] = questions(X[:, sy], y, tr, te, r)[1]
    o["age and sex"] = questions(X[:, :2], y, tr, te, r)[1]
    CK, cn = Q["chk"], Q["chk_names"]
    bl = [i for i, n in enumerate(cn) if n.startswith("blank") or n in ("description blank", "scan not done")]
    fill = np.nan_to_num(CK, nan=1.0)
    for n, j in (
        ("CONTROL blanks only", bl),
        ("CONTROL description length", [1]),
        ("CONTROL forbidden words", [2]),
    ):
        o[n] = questions(fill[:, j], y, tr, te, r)[1]
    ys = y.copy()
    g = np.random.default_rng(100 * r + f)
    for h in "01":
        i = np.flatnonzero(c == h)
        ys[i] = y[g.permutation(i)]
    o["CONTROL shuffled labels"] = questions(X, ys, tr, te, r)[1]
    for h in "01":
        t = tr[c[tr] == h]
        u = te[c[te] == h]
        z = questions(X, y, t, u, r)[1]
        o.setdefault("questions, own hospital", np.zeros(len(te)))[c[te] == h] = z
        t = tr[c[tr] != h]
        o.setdefault("questions, other hospital only", np.zeros(len(te)))[c[te] == h] = questions(
            X, y, t, u, r
        )[1]
    op = {}
    for n in (
        "questions",
        "Chiku",
        "questions + Chiku",
        "questions + Chiku + panel",
        "questions + Chiku 10 s",
    ):
        S0 = {"questions": q[0], "Chiku": e[90][0]}.get(n, cu.get(n))
        for h in "01":
            i, j = c[tr] == h, c[te] == h
            u = np.unique(S0[i])
            s1, s0 = np.sort(S0[i][y[tr][i] == 1]), np.sort(S0[i][y[tr][i] == 0])
            se, sp = 1 - np.searchsorted(s1, u, "right") / len(s1), np.searchsorted(s0, u, "right") / len(s0)
            t = u[np.argmax(np.minimum(se, sp))]
            k = o[n][j] > t
            op[n, h] = (
                k[y[te][j] == 1].sum(),
                (y[te][j] == 1).sum(),
                (~k)[y[te][j] == 0].sum(),
                (y[te][j] == 0).sum(),
            )
    return r, te, o, w, op


if __name__ == "__main__":
    R, W_, OP = {}, {}, {}
    with ProcessPoolExecutor(8) as ex:
        for r, te, o, w, op in ex.map(job, [(r, f) for r in range(5) for f in range(5)]):
            for k, v in o.items():
                R.setdefault(k, np.zeros((5, len(y))))[r, te] = v
            for k, v in w.items():
                W_.setdefault(k, []).append(v)
            for k, v in op.items():
                OP[k] = OP.get(k, np.zeros(4)) + v
    pickle.dump((R, W_, OP), open(REPO / "data/private/decision.pkl", "wb"))
    T = []
    for k in R:
        b = {h: bt(R, k, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        lo, hi = np.quantile(m[1:], [0.025, 0.975])
        T.append(dict(model=k, IHBAS=b["0"][0], MAX=b["1"][0], mean=m[0], lo=lo, hi=hi))
        print(f"{k:36} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{lo:.3f}, {hi:.3f}]")
    pd.DataFrame(T).to_csv(REPO / "results/decision.csv", index=False)
    print()
    for a, b in (
        ("questions + Chiku + panel", "questions"),
        ("questions + Chiku", "questions"),
        ("questions + Chiku 10 s", "questions"),
        ("questions + Chiku + panel", "Chiku + panel"),
        ("questions + Chiku 10 s", "questions + Chiku"),
    ):
        diff(R, a, b, f"{a} v {b}")
    known = np.nan_to_num(Q["chk"][:, 0], nan=1) == 0
    print("\nonly patients with a description:", known.sum())
    [
        print(
            f"{k:36}",
            [
                round(np.mean([ra(y[i], v[i]) for v in R[k]]), 3)
                for i in [np.flatnonzero(K & known & (c == h)) for h in "01"]
            ],
        )
        for k in ("questions", "Chiku", "questions + Chiku + panel")
    ]
    print("\nsens / spec at the training threshold")
    [
        print(f"{k[0]:30}{'IHBAS' if k[1] == '0' else 'MAX':6} {v[0] / v[1]:.2f} / {v[2] / v[3]:.2f}")
        for k, v in OP.items()
    ]
    w = np.array(W_["q"])
    o = np.argsort(-np.abs(w.mean(0)))
    print("\nquestion weights (+ = epilepsy)")
    [
        print(
            f"{QN[i]:34}{w[:, i].mean():+.3f}  same sign {max((w[:, i] > 0).mean(), (w[:, i] < 0).mean()):.0%}"
        )
        for i in o
    ]
    print({k: np.mean(v, 0).round(2) for k, v in W_.items() if k != "q"})
