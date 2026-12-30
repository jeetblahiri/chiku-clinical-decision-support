"""The deployable tool in use. Holding back on unclear patients, calibration, net benefit; everything set on training patients. python clinic.py"""

from stronger import *
from decision_ops import FORM

ARMS = {
    "8 questions": (FORM, 0),
    "8 questions + Chiku 10 s": (FORM, 1),
    "8 questions + Chiku + panel": (FORM, 90),
    "all questions + Chiku + panel": (list(QN), 90),
}
COV = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def run(X, E, Et, i, j, Y=None):
    A, B = imp(X, i, j)
    return lr(np.c_[A, E], y[i], c[i], 0.03).decision_function(np.c_[B, Et])


def job5(a):
    r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    A, B, _ = parts_eeg(r, f, tr, te)
    e1 = eeg(r, f, tr, te, 1)
    o = {}
    for n, (qs, k) in ARMS.items():
        X = Q["X"][:, [QN.index(q) for q in qs]]
        P, T = (
            (np.zeros((len(tr), 0)), np.zeros((len(te), 0)))
            if k == 0
            else (e1[0][:, None], e1[1][:, None]) if k == 1 else (A[:, [0, 3, 4]], B[:, [0, 3, 4]])
        )
        s = np.zeros(len(tr))
        sp = P if k else P
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=r).split(tr, cell(tr, y)):
            e = cent(P[a_], P[b_], tr[a_], tr[b_]) if k else (P[a_], P[b_])
            s[b_] = run(X, *e, tr[a_], tr[b_])
        t = run(X, *(cent(P, T, tr, te) if k else (P, T)), tr, te)
        p, act = np.zeros(len(te)), {}
        for h in "01":
            i, j = c[tr] == h, c[te] == h
            m = LogisticRegression(C=1e3).fit(s[i][:, None], y[tr][i])
            p[j] = m.predict_proba(t[j][:, None])[:, 1]
            u = np.sort(s[i])
            q1, q0 = np.sort(s[i][y[tr][i] == 1]), np.sort(s[i][y[tr][i] == 0])
            th = u[
                np.argmax(np.minimum(1 - np.searchsorted(q1, u) / len(q1), np.searchsorted(q0, u) / len(q0)))
            ]
            d = np.sort(np.abs(s[i] - th))
            for g in COV:
                act.setdefault(g, np.zeros(len(te), bool))[j] = np.abs(t[j] - th) >= (
                    0 if g == 1 else d[int(len(d) * (1 - g))]
                )
            act.setdefault("call", np.zeros(len(te), bool))[j] = t[j] > th
        o[n] = (t, p, act)
    return r, te, o


if __name__ == "__main__":
    S_, P_, A_ = {}, {}, {}
    with ProcessPoolExecutor(5) as ex:
        for r, te, o in ex.map(job5, [(r, f) for r in range(5) for f in range(5)]):
            for n, (t, p, act) in o.items():
                S_.setdefault(n, np.zeros((5, len(y))))[r, te] = t
                P_.setdefault(n, np.zeros((5, len(y))))[r, te] = p
                for g, v in act.items():
                    A_.setdefault((n, g), np.zeros((5, len(y)), bool))[r, te] = v
    pickle.dump((S_, P_, A_), open(REPO / "data/private/clinic.pkl", "wb"))
    rows = []
    print(
        "share answered | per hospital: AUC among the answered, sensitivity/specificity, PPV/NPV at the hospital's own mix"
    )
    for n in ARMS:
        for g in COV:
            L = []
            for h in "01":
                i = (c == h) & K
                v = []
                for r in range(5):
                    a, k = A_[n, g][r] & i, A_[n, "call"][r]
                    e, m = a & (y == 1), a & (y == 0)
                    v.append(
                        [
                            a.sum() / i.sum(),
                            ra(y[a], S_[n][r][a]),
                            k[e].mean(),
                            (~k[m]).mean(),
                            y[a & k].mean(),
                            1 - y[a & ~k].mean(),
                        ]
                    )
                L.append(np.mean(v, 0))
            rows.append(
                dict(
                    tool=n,
                    target=g,
                    **{
                        f"{q}_{h}": x
                        for h, l in zip(("IHBAS", "MAX"), L)
                        for q, x in zip(("answered", "auc", "sens", "spec", "ppv", "npv"), l)
                    },
                )
            )
            print(
                f"{n:32}{g:4.0%} "
                + " | ".join(
                    f"{h} {l[0]:.0%}: {l[1]:.3f}, {l[2]:.2f}/{l[3]:.2f}, {l[4]:.2f}/{l[5]:.2f}"
                    for h, l in zip(("IHBAS", "MAX"), L)
                )
                + f" | mean AUC {(L[0][1] + L[1][1]) / 2:.3f}"
            )
    pd.DataFrame(rows).to_csv(REPO / "results/clinic_coverage.csv", index=False)
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    print("\ncalibration (slope 1 and offset 0 are perfect); mean over partitions")
    for n in ARMS:
        for h, hn in (("0", "IHBAS"), ("1", "MAX")):
            i = (c == h) & K
            q = [
                (
                    lambda m: (
                        m.coef_[0, 0],
                        m.intercept_[0],
                        np.mean((p[i] - y[i]) ** 2),
                        y[i].mean() * (1 - y[i].mean()),
                    )
                )(LogisticRegression(C=1e6).fit(lg(p[i])[:, None], y[i]))
                for p in P_[n]
            ]
            q = np.mean(q, 0)
            print(f"  {n:32}{hn:6} slope {q[0]:.2f} offset {q[1]:+.2f} Brier {q[2]:.3f} (no tool {q[3]:.3f})")
    n = "8 questions + Chiku + panel"
    print("\nstated chance of epilepsy v what was found (all patients)")
    p = np.concatenate([v[K] for v in P_[n]])
    yy = np.tile(y[K], 5)
    b = np.digitize(p, (0.3, 0.5, 0.7, 0.85, 0.95))
    [
        print(
            f"  {l}: patients {np.mean(b == k):.0%}, epilepsy found {yy[b == k].mean():.2f}, stated {p[b == k].mean():.2f}"
        )
        for k, l in enumerate(("<.30", ".30-.50", ".50-.70", ".70-.85", ".85-.95", ">.95"))
        if (b == k).any()
    ]
    print(
        "\nnet benefit per 100 patients of calling epilepsy at a required certainty, after setting both groups equal (50:50)"
    )
    for n in ("treat all", "8 questions", "8 questions + Chiku 10 s", "8 questions + Chiku + panel"):
        L = []
        for pt in (0.3, 0.5, 0.7, 0.8, 0.9):
            v = []
            for h in "01":
                i = (c == h) & K
                pr = y[i].mean()
                for r in range(5):
                    p = (
                        np.ones(i.sum())
                        if n == "treat all"
                        else (lambda q: 1 / (1 + np.exp(-(lg(q) - lg(np.array([pr]))[0]))))(P_[n][r][i])
                    )
                    k = p >= pt
                    v.append(50 * k[y[i] == 1].mean() - 50 * k[y[i] == 0].mean() * pt / (1 - pt))
            L.append(np.mean(v))
        print(f"  {n:32}" + "  ".join(f"{pt}: {v:5.1f}" for pt, v in zip((0.3, 0.5, 0.7, 0.8, 0.9), L)))
    R = pickle.load(open(REPO / "data/private/stronger.pkl", "rb"))
    F = pickle.load(open(REPO / "data/private/freetext.pkl", "rb"))
    D3 = pickle.load(open(REPO / "data/private/decision_trees.pkl", "rb"))
    zz = lambda V: np.stack(
        [
            sum(np.where((c == h) & K, (v - v[(c == h) & K].mean()) / v[(c == h) & K].std(), 0) for h in "01")
            for v in V
        ]
    )
    av = zz(R["Chiku + panel", "average of four"])
    ft_ = zz(D3["linear: + fine-tuned Chiku + panel"])
    tx = zz(F["real", "questions + text + Chiku + panel"])
    W2 = {
        "average of four + fine-tuned Chiku": av + ft_,
        "EXPLORATORY average of four + free text": av + tx,
        "EXPLORATORY everything": av + ft_ + tx,
    }
    print("\nequal averages, nothing tuned")
    for k in W2:
        b = {h: bt(W2, k, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        print(
            f"  {k:42} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{np.quantile(m[1:], .025):.3f}, {np.quantile(m[1:], .975):.3f}]"
        )
    kn = np.nan_to_num(Q["chk"][:, 0], nan=1) == 0
    cm = (np.isnan(Q["X"][:, [QN.index(q) for q in FORM]]).sum(1) == 0) & kn
    print(
        "\n8 questions + Chiku + panel by completeness:",
        {
            l: (
                int((m & K).sum()),
                [
                    round(np.mean([ra(y[i], s[i]) for s in S_["8 questions + Chiku + panel"]]), 3)
                    for i in [np.flatnonzero(K & m & (c == h)) for h in "01"]
                ],
            )
            for l, m in (("all 8 answered", cm), ("something blank", ~cm))
        },
    )
