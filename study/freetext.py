"""Words of the episode description, diagnostic words removed. python freetext.py"""

from stronger import *
import re as re_
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression as LR


def ft(a):
    r, f, TX, arm = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    TX = np.array(TX, dtype=object)
    A, B, _ = parts_eeg(r, f, tr, te)
    q = questions(Q["X"], y, tr, te, r)

    def tx(i, j):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True).fit(TX[i])
        p, u = v.transform(TX[i]), v.transform(TX[j])
        m = LR(C=1.0, max_iter=500).fit(p, y[i], sample_weight=balance(c[i], y[i]))
        s = m.decision_function(u)
        has = np.array([bool(t) for t in TX[j]])
        mu = {
            h: (lambda k: m.decision_function(p)[k].mean() if k.any() else 0.0)(
                (c[i] == h) & np.array([bool(t) for t in TX[i]])
            )
            for h in "01"
        }
        return np.where(has, s, [mu[h] for h in c[j]])

    s = np.zeros(len(tr))
    for a_, b_ in StratifiedKFold(4, shuffle=True, random_state=r).split(tr, cell(tr, y)):
        s[b_] = tx(tr[a_], tr[b_])
    w = (s / s.std(), tx(tr, te) / s.std())
    e = [(A[:, j], B[:, j]) for j in (0, 3, 4)]
    return (
        arm,
        r,
        te,
        {
            "text": w[1],
            "questions + text": stack([q[:2], w], y, tr, te)[1],
            "questions + text + Chiku + panel": stack([q[:2], w] + e, y, tr, te)[1],
        },
    )


if __name__ == "__main__":
    from texts import texts

    T0 = texts()
    known = np.array([bool(t) for t in T0])
    print("descriptions", known.mean().round(2))
    R = {}
    g = np.random.default_rng(0)
    Tn = T0.copy()
    for h in "01":
        i = np.flatnonzero((c == h) & known)
        Tn[i] = T0[g.permutation(i)]
    with ProcessPoolExecutor(4) as ex:
        for arm, r, te, o in ex.map(
            ft,
            [
                (r, f, list(t), n)
                for n, t in (("real", T0), ("texts swapped between patients", Tn))
                for r in range(5)
                for f in range(5)
            ],
        ):
            for k, v in o.items():
                R.setdefault((arm, k), np.zeros((5, len(y))))[r, te] = v
    for k in R:
        b = {h: bt(R, k, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        print(
            f"{k[0]:32}{k[1]:36} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{np.quantile(m[1:], .025):.3f}, {np.quantile(m[1:], .975):.3f}]"
        )
    pickle.dump(R, open(REPO / "data/private/freetext.pkl", "wb"))
