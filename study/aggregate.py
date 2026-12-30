"""Aggregation study, frozen Chiku. python aggregate.py fit | report"""

import warnings
from pooled import *
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
ENC = ("tuh_distill_r0", "tuh_distill_r1", "tuh_distill_r2")
MEANT, MAXT = np.r_[0:48, 96:1008], np.r_[48:96, 1008:1920]


def wins(n):
    Z = np.load(REPO / f"data/win_{n}.npy", mmap_mode="r")
    N = np.load(REPO / "data/win_count.npy")
    return Z, np.stack([np.linspace(0, k - 1, 60).round().astype(int) for k in N])


def logcov(g):
    v = (g - g.mean((0, 1))) / g.std((0, 1))
    v = v - v.mean(1, keepdims=True)
    C = np.einsum("pwd,pwe->pde", v, v) / 60 + 0.05 * np.eye(48)
    w, V = np.linalg.eigh(C)
    return np.einsum("pde,pe,pfe->pdf", V, np.log(w), V)[:, *np.triu_indices(48)]


def feats(n):
    f = REPO / f"data/agg_{n}.npz"
    if f.exists():
        return n
    Z, J = wins(n)
    X = np.stack([Z[i][j] for i, j in enumerate(J)])
    S = np.sort(X, 1)
    m, sd = X.mean(1), X.std(1)
    q = lambda a: S[:, int(round(a * 59))]
    o = {
        "mean": m,
        "median": (S[:, 29] + S[:, 30]) / 2,
        "trimmed mean": S[:, 12:48].mean(1),
        "maximum": S[:, -1],
        "minimum": S[:, 0],
        "standard deviation": sd,
        "10/50/90th percentiles": np.concatenate([q(0.1), q(0.5), q(0.9)], 1),
        "mean + standard deviation": np.concatenate([m, sd], 1),
        "covariance across windows": logcov(X[..., :48].astype(np.float64)).astype(np.float32),
        "top 10% of windows": S[:, -6:].mean(1),
        "one middle window": X[:, 30],
        "mean, token average only": m[:, MEANT],
        "mean, token maximum only": m[:, MAXT],
    }
    np.savez(f, **o)
    return n


_A = {}


def ff(a):
    n, k, r, tr, te, y, c, st = a
    if (n, k) not in _A:
        _A.clear()
        _A[n, k] = np.load(REPO / f"data/agg_{n}.npz")[k]
    return n, k, r, te, fit1(("T1", k, r, 0, _A[n, k], y, c, st, tr, te))[4]


def fw(a):
    """classifier trained on single windows of the training patients -> scores of all 60 windows of the test patients"""
    n, r, tr, te, y, c = a
    Z, J = wins(n)
    rng = np.random.default_rng(r)
    X = np.concatenate([Z[i][np.sort(rng.choice(J[i], 12, replace=False))] for i in tr])
    Y, K = np.repeat(y[tr], 12), np.repeat(c[tr], 12)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    w, V = np.linalg.eigh(X.T @ X / len(X))
    V = V[:, -200:]
    B = X @ V
    g = np.repeat(np.random.default_rng(1).permutation(len(tr)) % 4, 12) == 0
    W = balance(K, Y)
    S = {}
    for C in (1e-4, 1e-3, 1e-2):
        p = (
            LogisticRegression(C=C, max_iter=500)
            .fit(B[~g], Y[~g], sample_weight=W[~g])
            .decision_function(B[g])
            .reshape(-1, 12)
            .mean(1)
        )
        S[C] = np.mean([roc_auc_score(Y[g][::12][K[g][::12] == h], p[K[g][::12] == h]) for h in np.unique(c)])
    m = LogisticRegression(C=max(S, key=S.get), max_iter=500).fit(B, Y, sample_weight=W)
    return n, r, te, np.stack([((Z[i][J[i]] - mu) / sd @ V) @ m.coef_[0] + m.intercept_[0] for i in te])


SCORE = {
    "mean": lambda s: s.mean(-1),
    "median": lambda s: np.median(s, -1),
    "trimmed mean": lambda s: np.sort(s, -1)[..., 12:48].mean(-1),
    "vote (share of windows)": lambda s: (s > 0).mean(-1) + 1e-6 * s.mean(-1),
    "log-mean-exp": lambda s: np.log(np.exp((s - s.max(-1, keepdims=True))).mean(-1)) + s.max(-1),
    "top 25%": lambda s: np.sort(s, -1)[..., -15:].mean(-1),
    "top 10%": lambda s: np.sort(s, -1)[..., -6:].mean(-1),
    "maximum": lambda s: s.max(-1),
    "bottom 25%": lambda s: np.sort(s, -1)[..., :15].mean(-1),
    "minimum": lambda s: s.min(-1),
    "standard deviation": lambda s: s.std(-1),
}


def rep(a):
    n, S, S0, ks, y, c, B = a
    f = lambda i, s, k: np.mean([ra(y[j], s[j]) for h in ("IHBAS", "MAX") for j in [i[k[i] & (c[i] == h)]]])
    al = np.arange(len(y))
    o = {}
    for g, k in ks.items():
        b = np.array([[np.mean([f(i, s, k) for s in T[:2]]) for T in (S, S0)] for i in B])
        o[g] = (
            np.mean([f(al, s, k) for s in S]),
            *np.quantile(b[:, 0], [0.025, 0.975]),
            np.mean([f(al, s, k) for s in S]) - np.mean([f(al, s, k) for s in S0]),
            *np.quantile(b[:, 0] - b[:, 1], [0.025, 0.975]),
        )
    return n, o


def subsets(d):
    ied = (
        pd.read_csv(REPO / "data/lock.csv", keep_default_na=False)
        .set_index("pid")
        .ied.reindex(d.pid)
        .fillna("")
        .to_numpy()
    )
    m = (d.y == 0).to_numpy()
    G = groups_(d)
    return {
        "everyone": G["everyone"],
        "drug-free mimickers v epilepsy": G["B free mim v all epi"],
        "drug-free both": G["A free v free"],
        "epilepsy with discharges": m | (ied == "yes"),
        "epilepsy without discharges": m | (~m & (ied == "no")),
    }


def table(X, S0, d, title, out):
    y, c = d.y.to_numpy(), d.center.to_numpy().astype(str)
    ks = subsets(d)
    B = boot(d, 300)
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(rep, [(n, S, S0, ks, y, c, B) for n, S in X.items()]))
    x = pd.DataFrame(
        [
            dict(strategy=n, group=g, auc=v[0], lo=v[1], hi=v[2], diff=v[3], dlo=v[4], dhi=v[5])
            for n, o in R
            for g, v in o.items()
        ]
    )
    x.to_csv(REPO / f"results/{out}.csv", index=False)
    print("\n" + title)
    q = (
        x.assign(
            t=[
                f"{a:.3f} ({e:+.3f}{'*' if l > 0 or h < 0 else ' '})"
                for a, e, l, h in zip(x.auc, x["diff"], x.dlo, x.dhi)
            ]
        )
        .pivot(index="strategy", columns="group", values="t")
        .loc[list(X), list(ks)]
    )
    print(q.to_string())


if __name__ == "__main__":
    d, _ = everyone()
    y, c, st = d.y.to_numpy(), d.center.to_numpy().astype(str), d.status.to_numpy().astype(str)
    F = parts(d)
    if sys.argv[1] == "fit":
        with ProcessPoolExecutor(3) as ex:
            list(ex.map(feats, ENC))
        keys = np.load(REPO / f"data/agg_{ENC[0]}.npz").files
        P = {}
        with ProcessPoolExecutor(8) as ex:
            for n, k, r, te, p in ex.map(
                ff,
                [(n, k, r, tr, te, y, c, st) for n in ENC for k in keys for r in range(5) for tr, te in F[r]],
                chunksize=25,
            ):
                P.setdefault((n, k), np.full((5, len(d)), np.nan))[r, te] = p
        pickle.dump(P, open(REPO / "results/agg_feature.pkl", "wb"))
        print("feature level done", flush=True)
        W = {}
        with ProcessPoolExecutor(5) as ex:
            for n, r, te, s in ex.map(
                fw, [(n, r, tr, te, y, c) for n in ENC for r in range(3) for tr, te in F[r]]
            ):
                W.setdefault(n, np.full((3, len(d), 60), np.nan, np.float32))[r, te] = s
        pickle.dump(W, open(REPO / "results/agg_window.pkl", "wb"))
        print("score level done")
    else:
        P = pickle.load(open(REPO / "results/agg_feature.pkl", "rb"))
        av = lambda V, k: np.stack([np.mean([zs(v[r], c) for v in V], 0) for r in range(k)])
        X = {k: av([P[n, k] for n in ENC], 5) for k in dict.fromkeys(k for _, k in P)}
        table(
            X, X["mean"], d, "I. FEATURE LEVEL (difference from mean; * interval excludes 0)", "agg_feature"
        )
        W = pickle.load(open(REPO / "results/agg_window.pkl", "rb"))
        Y_ = {k: av([f(W[n]) for n in ENC], 3) for k, f in SCORE.items()}
        table(Y_, Y_["mean"], d, "II. SCORE LEVEL (difference from mean)", "agg_score")
