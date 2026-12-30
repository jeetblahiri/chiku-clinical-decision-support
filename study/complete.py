"""Patients whose eight questions were all answered. Is it the answers, or easier patients? python complete.py"""

from stronger import *
from decision_ops import FORM

JF = [QN.index(q) for q in FORM]
X8 = Q["X"][:, JF]
CM = (np.isnan(X8).sum(1) == 0) & (np.nan_to_num(Q["chk"][:, 0], nan=1) == 0)


def job6(a):
    r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    A, B, _ = parts_eeg(r, f, tr, te)
    e1 = eeg(r, f, tr, te, 1)
    n0 = np.zeros((len(tr), 0)), np.zeros((len(te), 0))
    o = {}

    def go(X, E, Et, t=tr, m=None):
        m = np.ones(len(tr), bool) if m is None else m
        P, U = imp(X, t, te)
        return z(lr(np.c_[P, E[m]], y[t], c[t], 0.03).decision_function(np.c_[U, Et]), te)

    E, Et = cent(A[:, [0, 3, 4]], B[:, [0, 3, 4]], tr, te)
    T, Tt = cent(e1[0][:, None], e1[1][:, None], tr, te)
    o["EEG only"] = z(lr(E, y[tr], c[tr], 0.03).decision_function(Et), te)
    o["8 questions"] = go(X8, *n0)
    o["8 questions + Chiku 10 s"] = go(X8, T, Tt)
    o["8 questions + Chiku + panel"] = go(X8, E, Et)
    o["all questions + Chiku + panel"] = go(Q["X"], E, Et)
    m = CM[tr]
    o["8 questions + Chiku + panel, trained on complete patients"] = go(X8, E, Et, tr[m], m)
    g = np.random.default_rng(r * 5 + f)
    XM = (
        X8.copy()
    )  # erase answers of complete test patients in the pattern of incomplete training patients (diagnosis ignored)
    for i in te[CM[te]]:
        d = g.choice(tr[(c[tr] == c[i]) & ~CM[tr]])
        XM[i, np.isnan(X8[d])] = np.nan
    o["same patients, answers erased as in incomplete records"] = go(XM, E, Et)
    XM[np.ix_(te[CM[te]], range(3, 8))] = np.nan
    o["same patients, no description at all"] = go(XM, E, Et)
    XS = X8.copy()
    for h in "01":
        i = te[CM[te] & (c[te] == h)]
        XS[i] = X8[g.permutation(i)]
    o["same patients, answers swapped between them"] = go(XS, E, Et)
    return r, te, o


if __name__ == "__main__":
    R = {}
    with ProcessPoolExecutor(6) as ex:
        for r, te, o in ex.map(job6, [(r, f) for r in range(5) for f in range(5)]):
            for k, v in o.items():
                R.setdefault(k, np.zeros((5, len(y))))[r, te] = v
    pickle.dump((R, CM), open(REPO / "data/private/complete.pkl", "wb"))

    def boot(m):
        w = {}
        for h in "01":
            i = np.flatnonzero((c == h) & K & m)
            g = np.random.default_rng(0)
            q = np.ones((2001, len(i)))
            for v in (0, 1):
                j = np.flatnonzero(y[i] == v)
                q[1:, j] = g.multinomial(len(j), np.full(len(j), 1 / len(j)), 2000)
            w[h] = i, q
        return {
            k: [np.mean([aucs(s[w[h][0]], y[w[h][0]], w[h][1]) for s in v], 0) for h in "01"]
            for k, v in R.items()
        }

    ci = lambda v: f"{v[0]:.3f} [{np.quantile(v[1:], .025):.3f}, {np.quantile(v[1:], .975):.3f}]"
    sg = lambda v: f"{v[0]:+.3f} [{np.quantile(v[1:], .025):+.3f}, {np.quantile(v[1:], .975):+.3f}]"
    for l, m in (("ALL 8 ANSWERED", CM), ("SOMETHING BLANK", ~CM)):
        print(
            f"\n{l}: epilepsy/mimicker",
            {
                h: (int((K & m & (c == q) & (y == 1)).sum()), int((K & m & (c == q) & (y == 0)).sum()))
                for q, h in (("0", "IHBAS"), ("1", "MAX"))
            },
        )
        M = boot(m)
        for k, (a, b) in M.items():
            print(f"  {k:60} IHBAS {a[0]:.3f} MAX {b[0]:.3f} mean {ci((a + b) / 2)}")
        d = lambda p, q: sum(M[p]) / 2 - sum(M[q]) / 2
        print(
            "  EEG gain over 8 questions",
            sg(d("8 questions + Chiku + panel", "8 questions")),
            "| 10 s",
            sg(d("8 questions + Chiku 10 s", "8 questions")),
            "| cost of erasing",
            sg(d("same patients, answers erased as in incomplete records", "8 questions + Chiku + panel")),
        )
    i = K & (y == 0)
    print(
        "\nmimicker kinds, complete v incomplete:",
        {
            l: pd.Series(
                [
                    (
                        "PNES"
                        if "PNE" in t or "DISSOC" in t or "PSYCHOG" in t
                        else "syncope" if "SYNC" in t else "other"
                    )
                    for t in Q["type"][i & m]
                ]
            )
            .value_counts(normalize=True)
            .round(2)
            .to_dict()
            for l, m in (("complete", CM), ("incomplete", ~CM))
        },
    )
