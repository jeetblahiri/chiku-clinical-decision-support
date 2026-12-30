"""Drug-controlled training, frozen readouts. python drug_train.py main|rest   -> results/drug_{part}.pkl: {(train, feature): 5 x n held-out scores}"""

import pickle
from drug_effect import *


def parts(d):
    s = (d.center + d.y.astype(str) + d.status).to_numpy()
    return [list(StratifiedKFold(5, shuffle=True, random_state=500 + r).split(s, s)) for r in range(5)]


def fit1(a):
    t, k, r, f, M, y, c, st, tr, te = a
    if t == "T3":
        tr = tr[st[tr] == "free"]
    K = np.char.add(c, st) if t == "T2" else c
    mu, sd, w, b = ridge(M[tr], y[tr], K[tr], 0)
    return t, k, r, te, (M[te] - mu) / sd @ w + b


def groups_(d):
    y, s = d.y.to_numpy(), d.status.to_numpy()
    m, f, x = y == 0, s == "free", s == "exposed"
    return {
        "A free v free": f,
        "B free mim v all epi": (m & f) | ~m,
        "B-exposed free mim v exposed epi": (m & f) | (~m & x),
        "C exposed v exposed": x,
        "everyone": np.ones(len(y), bool),
    }


if __name__ == "__main__":
    part = sys.argv[1]
    d, A = bank()
    y, c, st = d.y.to_numpy(), d.center.to_numpy().astype(str), d.status.to_numpy().astype(str)
    F = parts(d)
    main = [("raw", "SME"), ("raw", "band power")] + [(f"tuh_distill_r{i}", "mean3") for i in range(3)]
    keys = main if part == "main" else [k for k in A if k not in main]
    J = [
        (t, k, r, 0, A[k], y, c, st, tr, te)
        for k in keys
        for t in ("T1", "T2", "T3")
        for r in range(5)
        for tr, te in F[r]
    ]
    P = {}
    with ProcessPoolExecutor(7) as ex:
        for t, k, r, te, p in ex.map(fit1, J, chunksize=3):
            P.setdefault((t, k), np.full((5, len(d)), np.nan))[r, te] = p
    assert not any(np.isnan(v).any() for v in P.values())
    pickle.dump((d.pid.to_numpy(), P), open(REPO / f"results/drug_{part}.pkl", "wb"))
    print(part, len(P), "score sets")
