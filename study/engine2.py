"""Panel, nested stack, other encoders. python engine2.py panel | stack | sizes"""

import warnings

warnings.filterwarnings("ignore")
from aggregate import *
from sklearn.model_selection import StratifiedKFold

_D = {}


def G(k):
    if k not in _D:
        if isinstance(k, tuple):
            _D.update(everyone()[1])
        elif k in ("panel", "lag"):
            _D[k] = np.load(REPO / "data/panel.npz")[k]
        elif k.startswith("size:") or k.startswith("fm:"):
            _D[k] = np.load(REPO / f"data/{k.replace(':', '_')}.npz")["X"]
        elif k == "panel + lag":
            _D[k] = np.concatenate([G("panel"), G("lag")], 1)
        else:
            raise KeyError(k)
    return _D[k]


def fold(X, y, c, tr, te, r):
    mu, sd, w, q = ridge(X[tr], y[tr], c[tr], r)
    s = (X[tr] - mu) / sd @ w + q
    return ((X[te] - mu) / sd @ w + q - s.mean()) / s.std()


def one_(a):
    k, r, tr, te, y, c = a
    X = G(k).astype(np.float64)
    return k, r, te, fold(X, y, c, tr, te, r)


def inner(a):
    """inner out-of-fold scores on the training patients and outer test scores, for one feature set"""
    k, r, f, tr, te, y, c = a
    X = G(k).astype(np.float64)
    s = np.zeros(len(tr))
    for a_, b_ in StratifiedKFold(4, shuffle=True, random_state=r).split(
        tr, np.char.add(c[tr], y[tr].astype(str))
    ):
        s[b_] = fold(X, y, c, tr[a_], tr[b_], r)
    return k, r, f, s, fold(X, y, c, tr, te, r)


if __name__ == "__main__":
    d, _ = everyone()
    y, c = d.y.to_numpy(), d.center.to_numpy().astype(str)
    FO = parts(d)
    W = pickle.load(open(REPO / "results/pooled.pkl", "rb"))
    ch = np.stack(
        [np.mean([zs(W[f"tuh_distill_r{i}", "mean3"][r], c) for i in range(3)], 0) for r in range(5)]
    )
    BGR = np.stack([np.mean([zs(W[k][r], c) for k in BG], 0) for r in range(5)])
    mode = sys.argv[1]
    if mode in ("panel", "sizes", "fms"):
        KS = (
            ["panel", "lag", "panel + lag"]
            if mode == "panel"
            else (
                sorted("size:" + p.stem[5:] for p in (REPO / "data").glob("size_*.npz"))
                if mode == "sizes"
                else sorted("fm:" + p.stem[3:] for p in (REPO / "data").glob("fm_*.npz"))
            )
        )
        P = {}
        with ProcessPoolExecutor(7) as ex:
            for k, r, te, p in ex.map(
                one_, [(k, r, tr, te, y, c) for k in KS for r in range(5) for tr, te in FO[r]], chunksize=5
            ):
                P.setdefault(k, np.zeros((5, len(y))))[r, te] = p
        pickle.dump(P, open(REPO / f"results/engine_{mode}.pkl", "wb"))
        z = lambda p: np.stack([zs(v, c) for v in p])
        X = {"Chiku mean": ch} | {k: z(v) for k, v in P.items()}
        if mode == "panel":
            X["Chiku-background + panel"] = z(BGR) + z(P["panel + lag"])
        table(X, ch, d, f"{mode} (difference from Chiku mean)", f"engine_{mode}")
    else:
        KS = [(f"tuh_distill_r{i}", k) for i in range(3) for k in STAT] + [
            ("raw", "SME"),
            ("raw", "band power"),
            "panel",
            "lag",
        ]
        R = {}
        with ProcessPoolExecutor(7) as ex:
            for k, r, f, s, t in ex.map(
                inner,
                [(k, r, f, tr, te, y, c) for k in KS for r in range(5) for f, (tr, te) in enumerate(FO[r])],
                chunksize=5,
            ):
                R[k, r, f] = s, t
        bl = {"Chiku": KS[:12], "SME": KS[12:13], "band power": KS[13:14], "panel": KS[14:]}
        P = {
            n: np.zeros((5, len(y)))
            for n in ("equal weights, all four", "nested stack, all four", "Chiku + panel, equal")
        }
        for r in range(5):
            for f, (tr, te) in enumerate(FO[r]):
                A, B = (
                    np.stack([np.mean([R[k, r, f][j] for k in v], 0) for v in bl.values()], 1) for j in (0, 1)
                )
                s = A.std(0)
                m = LogisticRegression(C=1.0, max_iter=500).fit(
                    A / s, y[tr], sample_weight=balance(c[tr], y[tr])
                )
                P["nested stack, all four"][r, te] = B / s @ m.coef_[0]
                P["equal weights, all four"][r, te] = (B / s).sum(1)
                P["Chiku + panel, equal"][r, te] = B[:, 0] / s[0] + B[:, 3] / s[3]
        S0 = np.stack(
            [
                fuse(
                    {k: W[k][r] for b in SETS["Chiku-background + SME + band power"] for k in b},
                    SETS["Chiku-background + SME + band power"],
                    lambda p: zs(p, c),
                )
                for r in range(5)
            ]
        )
        z = lambda p: np.stack([zs(v, c) for v in p])
        pickle.dump(P, open(REPO / "results/engine_stack.pkl", "wb"))
        table(
            {"final model so far": S0} | {k: z(v) for k, v in P.items()},
            S0,
            d,
            "stack (difference from the final model)",
            "engine_stack",
        )
