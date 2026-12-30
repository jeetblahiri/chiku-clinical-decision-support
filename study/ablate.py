"""Ablations with the deployable linear model. python ablate.py -> data/private/ablate.pkl, results/ablate.csv"""

from stronger import *
from decision_ops import FORM

GR = {
    "timing (age, first and last episode, count)": QN[0:1] + QN[2:7],
    "sex": ["female"],
    "body signs in the attack": [
        "loses consciousness",
        "bites tongue",
        "froths at the mouth",
        "clenches teeth",
        "body goes stiff",
        "jerks or shakes",
        "eyes roll up",
        "loses urine",
        "turns to one side",
        "one side of the body",
        "falls",
        "stares or stops",
    ],
    "before, after, asleep": ["happens in sleep", "warning feeling before", "confused or drowsy after"],
    "symptoms that suggest a mimicker": [
        "faints or blacks out",
        "dizzy",
        "mood or behaviour",
        "breath, heart or sweating",
        "pain, numbness or weakness",
        "speech trouble",
        "vision trouble",
    ],
    "other illnesses": list(QN[-4:]),
}
assert sorted(sum(GR.values(), [])) == sorted(QN)


def fitl(X, E, Et, tr, te, C=0.03):
    A, B = imp(X, tr, te) if X.shape[1] else (np.zeros((len(tr), 0)), np.zeros((len(te), 0)))
    return z(lr(np.c_[A, E], y[tr], c[tr], C).decision_function(np.c_[B, Et]), te)


def ab(a):
    r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"]
    A, B, N = parts_eeg(r, f, tr, te)
    E, Et = cent(A, B, tr, te)
    o = {}
    al = list(range(len(QN)))
    jf = [QN.index(n) for n in FORM]
    n0 = np.zeros((len(tr), 0)), np.zeros((len(te), 0))
    cp = [0, 3, 4]
    o["full", "all questions + all EEG"] = fitl(X, E, Et, tr, te)
    o["full", "all questions + Chiku + panel"] = fitl(X, E[:, cp], Et[:, cp], tr, te)
    o["full", "questions only"] = fitl(X, *n0, tr, te)
    o["full", "all EEG only"] = fitl(X[:, []], E, Et, tr, te)
    o["full", "8 questions + all EEG"] = fitl(X[:, jf], E, Et, tr, te)
    o["full", "8 questions + Chiku + panel"] = fitl(X[:, jf], E[:, cp], Et[:, cp], tr, te)
    o["full", "8 questions only"] = fitl(X[:, jf], *n0, tr, te)
    for j in al:
        k = [i for i in al if i != j]
        o["remove question", QN[j]] = fitl(X[:, k], E, Et, tr, te)
        o["question alone", QN[j]] = fitl(X[:, [j]], *n0, tr, te)
        o["question + EEG", QN[j]] = fitl(X[:, [j]], E, Et, tr, te)
    for j in jf:
        o["8-question form without", QN[j]] = fitl(
            X[:, [i for i in jf if i != j]], E[:, cp], Et[:, cp], tr, te
        )
    for g, v in GR.items():
        k = [i for i in al if QN[i] not in v]
        o["remove group", g] = fitl(X[:, k], E, Et, tr, te)
        o["group alone", g] = fitl(X[:, [i for i in al if i not in k]], *n0, tr, te)
    for j, n in enumerate(N):
        k = [i for i in range(len(N)) if i != j]
        o["remove EEG part", n] = fitl(X, E[:, k], Et[:, k], tr, te)
        o["questions + one EEG part", n] = fitl(X, E[:, [j]], Et[:, [j]], tr, te)
        o["EEG part alone", n] = z(B[:, j], te)
    k = [i for i in range(len(N)) if "Chiku" not in N[i]]
    o["remove EEG part", "every Chiku"] = fitl(X, E[:, k], Et[:, k], tr, te)
    g = np.random.default_rng(r * 5 + f)
    for s in (0.25, 0.5, 0.75):
        q = np.zeros((4, len(te)))
        q2 = np.zeros((4, len(te)))
        for d in range(4):
            i = np.sort(
                np.concatenate(
                    [
                        g.choice(np.flatnonzero(cell(tr, y) == u), int(s * (cell(tr, y) == u).sum()), False)
                        for u in np.unique(cell(tr, y))
                    ]
                )
            )
            q[d] = fitl(X, E[i], Et, tr[i], te)
            q2[d] = fitl(X, *(np.zeros((len(i), 0)), n0[1]), tr[i], te)
        for d in range(4):
            o["training share", f"{s:.0%} of patients, draw {d}"] = q[d]
            o["training share, questions only", f"{s:.0%} of patients, draw {d}"] = q2[d]
    return r, te, o


if __name__ == "__main__":
    import time

    t = time.time()
    R = {}
    with ProcessPoolExecutor(5) as ex:
        for r, te, o in ex.map(ab, [(r, f) for r in range(5) for f in range(5)]):
            for k, v in o.items():
                R.setdefault(k, np.zeros((5, len(y))))[r, te] = v
    pickle.dump(R, open(REPO / "data/private/ablate.pkl", "wb"))
    M = {k: (bt(R, k, "0").mean(0), bt(R, k, "1").mean(0)) for k in R}
    ref = M["full", "all questions + all EEG"]
    r8 = M["full", "8 questions + Chiku + panel"]
    T = []
    for k, (a, b) in M.items():
        base = r8 if k[0].startswith("8-") else ref
        d = (a + b - base[0] - base[1]) / 2
        T.append(
            dict(
                kind=k[0],
                what=k[1],
                IHBAS=a[0],
                MAX=b[0],
                mean=(a[0] + b[0]) / 2,
                change=d[0],
                lo=np.quantile(d[1:], 0.025),
                hi=np.quantile(d[1:], 0.975),
            )
        )
    T = pd.DataFrame(T)
    T.to_csv(REPO / "results/ablate.csv", index=False)
    for k, g in T.groupby("kind", sort=False):
        if k.startswith("training"):
            g = (
                g.assign(what=g.what.str.split(",").str[0])
                .groupby("what")[["IHBAS", "MAX", "mean"]]
                .mean()
                .reset_index()
            )
        elif k != "full":
            g = g.sort_values("change", ascending=k.startswith(("remove", "8-")))
        print(f"\n{k}")
        print(g.drop(columns=[x for x in ("kind",) if x in g]).round(3).to_string(index=False, header=False))
    print(round(time.time() - t), "s")
