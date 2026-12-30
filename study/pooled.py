"""Final model and comparators cross-validated on every usable patient. python pooled.py"""

from final_choice import *
from drug_refer import calls

RB = [(f"random_r{i}", k) for i in range(3) for k in STAT]
SETS = {
    "Chiku-background + SME + band power": (BG, SM, BP),
    "Chiku-background + SME": (BG, SM),
    "Chiku mean": (MEAN,),
    "Chiku-background": (BG,),
    "SME": (SM,),
    "band power": (BP,),
    "untrained-background": (RB,),
    "untrained-background + SME + band power": (RB, SM, BP),
}


def everyone():
    d, A = bank()
    t = pd.read_csv(REPO / "data/lock2.csv", keep_default_na=False)
    t = t[t.usable == 1]
    X = {}
    for n in [f"{b}_r{i}" for b in ("tuh_distill", "random") for i in range(3)]:
        z = np.load(REPO / f"data/lock2_{n}.npz")
        assert (z["pid"] == t.pid).all()
        X |= {(n, k): z[k] for k in STAT}
    z = np.load(REPO / "data/lock2_raw.npz")
    X["raw", "SME"], X["raw", "band power"] = z["sme"], z["power"]
    e = pd.concat(
        [
            d[["pid", "center", "y", "status"]].assign(new=0),
            t[["pid", "center", "y", "status"]].assign(new=1),
        ],
        ignore_index=True,
    )
    return e, {k: np.concatenate([A[k], X[k]]) for k in X}


def ev(a):
    n, g, S, C, k, y, c, B = a
    h2 = ("IHBAS", "MAX")
    f = lambda i, s: [ra(y[j], s[j]) for h in h2 for j in [i[k[i] & (c[i] == h)]]]

    def op(i):
        o = [
            (
                lambda j, w: (
                    len(w) / len(j),
                    q[w][y[w] == 1].mean(),
                    1 - q[w][y[w] == 0].mean(),
                    np.mean([ra(y[w[c[w] == h]], p[w[c[w] == h]]) for h in h2]),
                )
            )(i[k[i]], i[k[i] & (q[i] >= 0)])
            for p, q in zip(S[:2], C[:2])
        ]
        return np.mean(o, 0)

    al = np.arange(len(y))
    v = np.mean([f(al, s) for s in S], 0)
    full = np.mean(
        [
            (
                lambda w: (
                    len(w) / k.sum(),
                    q[w][y[w] == 1].mean(),
                    1 - q[w][y[w] == 0].mean(),
                    np.mean([ra(y[w[c[w] == h]], p[w[c[w] == h]]) for h in h2]),
                )
            )(np.flatnonzero(k & (q >= 0)))
            for p, q in zip(S, C)
        ],
        0,
    )
    return (
        n,
        g,
        v,
        np.array([np.mean([np.mean(f(i, s)) for s in S[:2]]) for i in B]),
        full,
        np.quantile([op(i) for i in B[:300]], [0.025, 0.975], 0),
    )


if __name__ == "__main__":
    d, A = everyone()
    y, c, st = d.y.to_numpy(), d.center.to_numpy().astype(str), d.status.to_numpy().astype(str)
    F = parts(d)
    f = REPO / "results/pooled.pkl"
    print(d.groupby(["center", "y", "status"]).size().unstack().to_string())
    if not f.exists():
        P = {}
        with ProcessPoolExecutor(8) as ex:
            for t, k, r, te, p in ex.map(
                fit1,
                [("T1", k, r, 0, A[k], y, c, st, tr, te) for k in A for r in range(5) for tr, te in F[r]],
                chunksize=4,
            ):
                P.setdefault(k, np.full((5, len(d)), np.nan))[r, te] = p
        pickle.dump(P, open(f, "wb"))
    P = pickle.load(open(f, "rb"))
    G = groups_(d)
    fr = G["A free v free"]
    B = boot(d, 500)
    S = {
        n: np.stack([fuse({k: P[k][r] for b in bl for k in b}, bl, lambda p: zs(p, c)) for r in range(5)])
        for n, bl in SETS.items()
    }
    Q = {n: np.stack([calls(p, F[r], c, fr, 0.5) for r, p in enumerate(v)]) for n, v in S.items()}
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(ev, [(n, g, S[n], Q[n], k, y, c, B) for g, k in G.items() for n in S]))
    ref = {(n, g): b for n, g, v, b, o, q in R}
    rows = []
    q2 = lambda b: np.quantile(b, [0.025, 0.975])
    for n, g, v, b, o, q in R:
        rows.append(
            dict(
                test=g,
                model=n,
                IHBAS=v[0],
                MAX=v[1],
                mean=np.mean(v),
                lo=q2(b)[0],
                hi=q2(b)[1],
                answered=o[0],
                sens=o[1],
                sens_lo=q[0, 1],
                sens_hi=q[1, 1],
                spec=o[2],
                spec_lo=q[0, 2],
                spec_hi=q[1, 2],
                auc_ans=o[3],
                auc_lo=q[0, 3],
                auc_hi=q[1, 3],
            )
        )
    x = pd.DataFrame(rows).round(3)
    x.to_csv(REPO / "results/pooled_report.csv", index=False)
    pd.set_option("display.width", 250)
    for g in G:
        print("\n" + g)
        print(x[x.test == g].drop(columns="test").to_string(index=False))
    a = "Chiku-background + SME + band power"
    print("\ndifferences, final model minus / Chiku-background minus untrained")
    for g in list(G)[:2] + ["everyone"]:
        for m, o in (
            (a, "SME"),
            (a, "band power"),
            (a, "untrained-background + SME + band power"),
            ("Chiku-background", "untrained-background"),
            ("Chiku-background", "band power"),
            ("Chiku-background", "SME"),
        ):
            e = ref[m, g] - ref[o, g]
            pe = {(n, h): np.mean(v) for n, h, v, *_ in R}
            print(
                f"  {g[:12]:12} {m} minus {o}: {pe[m, g] - pe[o, g]:+.3f} [{q2(e)[0]:+.3f}, {q2(e)[1]:+.3f}]"
            )
