"""Fewest questions, chosen inside training folds. python decision_min.py -> data/private/decision_min.pkl"""

from decision import *

KM = 12


def path(r, tr, te, X, E, Et, ks=KM):
    """greedy choice on inner folds of the training patients, EEG scores always in the model"""
    cv = [
        (a, b, *imp(X, tr[a], tr[b]))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=r).split(tr, cell(tr, y))
    ]
    ch, tr_auc = [], []
    ctr = lambda M, i: M - np.stack([M[c[i] == h].mean(0) for h in "01"])[c[i].astype(int)]
    Ec = ctr(E, tr) if E.shape[1] else E
    for _ in range(ks):
        best = (-1, None)
        for j in range(X.shape[1]):
            if j in ch:
                continue
            s = np.zeros(len(tr))
            q = ch + [j]
            for a, b, A, B in cv:
                s[b] = lr(np.c_[A[:, q], Ec[a]], y[tr[a]], c[tr[a]], 0.1).decision_function(
                    np.c_[B[:, q], Ec[b]]
                )
            v = au(y[tr], s, c[tr])
            if v > best[0]:
                best = (v, j)
        ch.append(best[1])
        tr_auc.append(best[0])
    return ch, tr_auc


def go(a):
    r, f, kind = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"]
    e = eeg(r, f, tr, te, 1 if kind == "10 s" else 90)
    E, Et = {
        "none": (np.zeros((len(tr), 0)), np.zeros((len(te), 0))),
        "10 s": (e[0][:, None], e[1][:, None]),
        "full": (np.c_[e[0], e[2]], np.c_[e[1], e[3]]),
    }[kind]
    ch, ta = path(r, tr, te, X, E, Et)
    A, B = imp(X, tr, te)
    O = []
    for h in "01":
        m = E[c[tr] == h].mean(0)
        E = E.astype(float)
        E[c[tr] == h] -= m
        Et = Et.astype(float)
        Et[c[te] == h] -= m
    for k in range(KM + 1):
        F = np.c_[A[:, ch[:k]], E], np.c_[B[:, ch[:k]], Et]
        O.append(lr(F[0], y[tr], c[tr], 0.1).decision_function(F[1]) if F[0].shape[1] else np.zeros(len(te)))
    return r, f, kind, te, ch, ta, O


if __name__ == "__main__":
    R, H = {}, {}
    with ProcessPoolExecutor(8) as ex:
        for r, f, kind, te, ch, ta, O in ex.map(
            go, [(r, f, k) for k in ("full", "10 s", "none") for r in range(5) for f in range(5)]
        ):
            H.setdefault(kind, []).append((ch, ta))
            for k, o in enumerate(O):
                R.setdefault((kind, k), np.zeros((5, len(y))))[r, te] = o
    pickle.dump((R, H), open(REPO / "data/private/decision_min.pkl", "wb"))
    for kind in ("full", "10 s", "none"):
        print(f"\nEEG in the model: {kind}. Number of questions -> AUC")
        for k in range(KM + 1):
            if kind == "none" and k == 0:
                continue
            b = {h: bt(R, (kind, k), h).mean(0) for h in "01"}
            m = (b["0"] + b["1"]) / 2
            print(
                f"  {k:2} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{np.quantile(m[1:], .025):.3f}, {np.quantile(m[1:], .975):.3f}]"
            )
        for k in (5, 8):
            n = pd.Series([QN[i] for ch, _ in H[kind] for i in ch[:k]]).value_counts()
            print(f"  first {k} chosen, folds of 25:", n.to_dict())
