"""Speed against other EEG methods, fixed short form, three-zone use. python decision_ops.py"""

from decision import *

FORM = [
    "years since first episode",
    "age now",
    "female",
    "mood or behaviour",
    "breath, heart or sweating",
    "pain, numbness or weakness",
    "froths at the mouth",
    "bites tongue",
]


def job4(a):
    r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"]
    j = [QN.index(n) for n in FORM]
    o, z = {}, {}
    q = questions(X[:, j], y, tr, te, r)
    o["short form"] = q[1]
    w = {"short form": (q[0], q[1])}
    for n, e in (
        ("short form + Chiku 10 s", [eeg(r, f, tr, te, 1)[:2]]),
        ("short form + Chiku", [eeg(r, f, tr, te)[:2]]),
        ("short form + Chiku + panel", [eeg(r, f, tr, te)[:2], eeg(r, f, tr, te)[2:]]),
    ):
        s = stack([q[:2]] + e, y, tr, te)
        o[n] = s[1]
        w[n] = s[:2]
    qa = questions(X, y, tr, te, r)
    e = eeg(r, f, tr, te)
    s = stack([qa[:2], e[:2], e[2:]], y, tr, te)
    w["all questions + Chiku + panel"] = s[:2]
    e = eeg(r, f, tr, te, 1)
    w["Chiku 10 s alone"] = e[:2]
    for n, (A, B) in w.items():
        for h in "01":
            i, k = c[tr] == h, c[te] == h
            p, m = A[i][y[tr][i] == 1], A[i][y[tr][i] == 0]
            u = np.unique(A[i])
            t = u[
                np.argmax(
                    np.minimum(
                        1 - np.searchsorted(np.sort(p), u, "right") / len(p),
                        np.searchsorted(np.sort(m), u, "right") / len(m),
                    )
                )
            ]
            cut = np.sort(np.abs(A[i] - t))
            for g in (1.0, 0.7, 0.5):
                M = 0 if g == 1 else cut[int(len(cut) * (1 - g))]
                a = np.abs(B[k] - t) >= M
                pr = B[k] > t
                yy = y[te][k]
                z[n, h, g] = np.array(
                    [
                        (pr & a & (yy == 1)).sum(),
                        (a & (yy == 1)).sum(),
                        (~pr & a & (yy == 0)).sum(),
                        (a & (yy == 0)).sum(),
                        a.sum(),
                        len(yy),
                    ],
                    float,
                )
    return r, te, o, z, qa[1]


if __name__ == "__main__":
    R, Z, QA = {}, {}, np.zeros((5, len(y)))
    with ProcessPoolExecutor(8) as ex:
        for r, te, o, z, qa in ex.map(job4, [(r, f) for r in range(5) for f in range(5)]):
            QA[r, te] = qa
            [R.setdefault(k, np.zeros((5, len(y)))).__getitem__(r).__setitem__(te, v) for k, v in o.items()]
            for k, v in z.items():
                Z[k] = Z.get(k, 0) + v
    print("fixed short form (chosen on all patients, so slightly optimistic)")
    for k in R:
        b = {h: bt(R, k, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        print(
            f"{k:32} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{np.quantile(m[1:], .025):.3f}, {np.quantile(m[1:], .975):.3f}]"
        )
    print("\nshare answered -> sensitivity / specificity")
    for n in dict.fromkeys(k[0] for k in Z):
        print(
            f"{n:32}",
            " | ".join(
                f"{g:.0%}: "
                + "  ".join(
                    f"{'IHBAS' if h == '0' else 'MAX'} {v[0] / v[1]:.2f}/{v[2] / v[3]:.2f} ({v[4] / v[5]:.0%})"
                    for h in "01"
                    for v in [Z[n, h, g]]
                )
                for g in (1.0, 0.7, 0.5)
            ),
        )
    st = lambda v: np.stack(
        [
            sum(np.where((c == h) & K, (s - s[(c == h) & K].mean()) / s[(c == h) & K].std(), 0) for h in "01")
            for s in v
        ]
    )
    q = st(QA)
    ks = (1, 3, 10, 90)
    ix = [0, 2, 4, 7]
    F = {
        n: np.load(REPO / f"data/short_{f}.npz")["O"][0]
        for n, f in (
            ("Chiku 2.5M", "S0"),
            ("Chiku 122K", "T0"),
            ("untrained 122K", "T0u"),
            ("untrained 2.5M", "S0u"),
            ("band power", "bands"),
        )
    } | {"SME": np.load(REPO / "data/short_sme.npz")["O"][:8]}
    X = {("q",): q} | {(n, k): q + 0.5 * st(v[i]) for n, v in F.items() for k, i in zip(ks, ix)}
    m = {k: (bt(X, k, "0").mean(0) + bt(X, k, "1").mean(0)) / 2 for k in X}
    g = lambda d: f"{d[0]:+.3f} [{np.quantile(d[1:], .025):+.3f},{np.quantile(d[1:], .975):+.3f}]"
    print(
        f"\nall questions {m['q',][0]:.3f}; + each EEG method (fixed weight .5) after 10 s, 30 s, 100 s, 900 s: AUC and gain over questions"
    )
    [print(f"{n:16}", "  ".join(f"{m[n, k][0]:.3f} {g(m[n, k] - m['q',])}" for k in ks)) for n in F]
    print("Chiku 122K minus, at 10 s:", {n: g(m["Chiku 122K", 1] - m[n, 1]) for n in F if n != "Chiku 122K"})
