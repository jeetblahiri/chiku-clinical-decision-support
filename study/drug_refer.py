"""Refer-on option with intervals, for every method, and the date-agreement check. python drug_refer.py"""

from drug_report import *


def calls(p, F, c, ref, cov):
    o = np.full(len(p), -1)
    for tr, te in F:
        for h in ("IHBAS", "MAX"):
            q = np.sort(p[tr[(c[tr] == h) & ref[tr]]])
            e = te[c[te] == h]
            u = np.searchsorted(q, p[e]) / len(q)
            o[e] = np.where(u >= 1 - cov / 2, 1, np.where(u < cov / 2, 0, -1))
    return o


def one_(a):
    m, g, cov, V, C, k, y, c, B = a

    def f(i):
        o = []
        for p, q in zip(V, C):
            j = i[k[i]]
            w = j[q[j] >= 0]
            o.append(
                [
                    len(w) / len(j),
                    q[w][y[w] == 1].mean(),
                    1 - q[w][y[w] == 0].mean(),
                    np.mean([ra(y[w[c[w] == h]], p[w[c[w] == h]]) for h in ("IHBAS", "MAX")]),
                ]
            )
        return np.mean(o, 0)

    b = np.stack([f(i) for i in B])
    return m, g, cov, f(np.arange(len(y))), np.quantile(b, [0.025, 0.975], 0)


if __name__ == "__main__":
    d = pd.read_csv(REPO / "data/drugs.csv", keep_default_na=False)
    y, c = d.y.to_numpy(), d.center.to_numpy()
    S = scores(d)
    F = parts(d)
    G = groups_(d)
    ref = G["A free v free"]
    B = boot(d, 300)
    J = []
    for m in [k[1] for k in S if k[0] == "T1"]:
        for cov in (0.3, 0.5):
            C = np.stack([calls(p, F[r], c, ref, cov) for r, p in enumerate(S["T1", m])])
            J += [(m, g, cov, S["T1", m], C, G[g], y, c, B) for g in list(G)[:2]]
    with ProcessPoolExecutor(7) as ex:
        R = list(ex.map(one_, J))
    x = (
        pd.DataFrame(
            [
                dict(
                    test=g[:1],
                    coverage=cov,
                    model=m,
                    answered=v[0],
                    sens=v[1],
                    sens_lo=q[0, 1],
                    sens_hi=q[1, 1],
                    spec=v[2],
                    spec_lo=q[0, 2],
                    spec_hi=q[1, 2],
                    auc=v[3],
                    auc_lo=q[0, 3],
                    auc_hi=q[1, 3],
                )
                for m, g, cov, v, q in R
            ]
        )
        .round(3)
        .sort_values(["test", "coverage"])
    )
    x.to_csv(REPO / "results/drug_refer.csv", index=False)
    print(x.to_string(index=False))
    ok = (pd.to_numeric(d.agree, errors="coerce") == 1).to_numpy()
    print(
        "\ndates agree only:",
        {
            g[:1]: (
                int((k & ok & (y == 0)).sum()),
                int((k & ok & (y == 1)).sum()),
                {
                    m: round(np.mean(auc(d, S["T1", m], k & ok)), 3)
                    for m in ("Chiku mean", "SME", "Chiku + SME")
                },
            )
            for g, k in list(G.items())[:2]
        },
    )
