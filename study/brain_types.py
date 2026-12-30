"""Background signal by seizure type and mimicker type. python brain_types.py -> data/private/brain.npz, results/brain_types.csv"""

from decision import *
import re as re_
from scipy import stats as ss

CH = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
]
BD = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
FE = [
    "total power",
    "delta",
    "theta",
    "alpha",
    "beta",
    "slowing (theta + delta over alpha + beta)",
    "main rhythm frequency",
    "theta synchrony",
    "alpha synchrony",
    "steadiness over time",
]


def feat(i):
    x = np.load(S / "hosp.npy", mmap_mode="r")[i].astype(np.float32) / 10
    x = x - x.mean(1, keepdims=True)
    x = x - x.mean(-1, keepdims=True)
    fr = np.fft.rfftfreq(400, 1 / 200)
    w = np.hanning(400)
    s = np.fft.rfft(x.reshape(90, 19, 5, 400) * w, axis=-1)
    P = (np.abs(s) ** 2).mean(2)
    b = lambda a, z: (fr >= a) & (fr < z)
    tot = P[..., b(1, 30)].sum(-1)
    m = np.median(P, 0)
    T = m[:, b(1, 30)].sum(-1)
    R = {n: m[:, b(*v)].sum(-1) / T for n, v in BD.items()}
    lf = b(4, 13)
    pk = (m[:, lf] * fr[lf]).sum(-1) / m[:, lf].sum(-1)
    sl = np.log((R["delta"] + R["theta"]) / (R["alpha"] + R["beta"]))

    def syn(a, z):  # imaginary part of coherency, blind to zero-lag volume conduction
        q = s[..., b(a, z)].transpose(1, 0, 2, 3).reshape(19, -1)
        C = q @ q.conj().T
        d = np.sqrt(np.real(np.diag(C)))
        v = np.abs(np.imag(C / d[:, None] / d))
        return v.sum(1) / 18

    st = -np.log(P[..., b(4, 13)].sum(-1)).std(0)
    return np.stack([np.log(T), *[np.log(R[n]) for n in BD], sl, pk, syn(4, 8), syn(8, 13), st]).astype(
        np.float32
    )


def groups():
    t = Q["type"]
    g = np.array([""] * len(y), dtype=object)
    for i, s in enumerate(t):
        if y[i] == 1:
            if "JME" in s:
                g[i] = "Myoclonic (JME)"
            elif "COMBINED" in s or "SSPE" in s or s == "":
                g[i] = ""
            elif re_.search(r"\bLT\b|LEFT", s):
                g[i] = "Focal, left"
            elif re_.search(r"\bRT\b|RIGHT", s):
                g[i] = "Focal, right"
            elif "FOCAL" in s:
                g[i] = "Focal, side not given"
            elif "GENERALI" in s or "GTCS" in s:
                g[i] = "Generalised tonic-clonic"
        elif re_.search(r"PNE|DISSOC|PSYCHOG|CONVERS|PANIC", s):
            g[i] = "Psychogenic"
        elif re_.search(r"SYNC|VASOV|CARDIO", s):
            g[i] = "Fainting (syncope)"
        elif re_.search(r"TIA|METAB", s):
            g[i] = "TIA or metabolic"
    return g


def fdr(p):
    o = np.argsort(p.ravel())
    q = np.empty(p.size)
    q[o] = np.minimum.accumulate((p.ravel()[o] * p.size / np.arange(1, p.size + 1))[::-1])[::-1]
    return np.minimum(q, 1).reshape(p.shape)


def contrast(F, a, b):
    """group a minus b in SD units, adjusted for age, age squared, sex, hospital: effect and p [features, sites]"""
    i = np.flatnonzero(a | b)
    A = Q["X"][i, 0]
    A = np.where(np.isnan(A), np.nanmean(A), A)
    sx = np.nan_to_num(Q["X"][i, 1], nan=0.5)
    h = (c[i] == "1").astype(float)
    M = np.c_[np.ones(len(i)), a[i], (A - 28) / 15, ((A - 28) / 15) ** 2, sx, h]
    M = M[:, [0, 1, 2, 3, 4] + ([5] if 0 < h.mean() < 1 else [])]
    Y = F[i].reshape(len(i), -1)
    V = np.linalg.inv(M.T @ M)
    B = V @ M.T @ Y
    E = Y - M @ B
    s2 = (E**2).sum(0) / (len(i) - M.shape[1])
    t = B[1] / np.sqrt(s2 * V[1, 1])
    return (B[1] / np.sqrt(s2)).reshape(F.shape[1:]), (2 * ss.t.sf(np.abs(t), len(i) - M.shape[1])).reshape(
        F.shape[1:]
    )


if __name__ == "__main__":
    f = REPO / "data/private/brain.npz"
    if not f.exists():
        with ProcessPoolExecutor(8) as ex:
            F = np.stack(list(ex.map(feat, range(len(y)), chunksize=16)))
        np.savez(f, F=F)
    F = np.load(f)["F"]
    G = groups()
    print("features", F.shape, "nan", np.isnan(F).sum())
    print(pd.crosstab(pd.Series(G[K]).replace("", "other"), pd.Series(np.where(c[K] == "0", "IHBAS", "MAX"))))
    mim = (y == 0) & K
    ep = (y == 1) & K
    free = (
        pd.concat(
            [
                pd.read_csv(REPO / f"data/{q}.csv", keep_default_na=False)[["pid", "status"]]
                for q in ("drugs", "lock2")
            ]
        )
        .set_index("pid")
        .status.reindex(Q["pid"])
        .to_numpy()
        == "free"
    )
    ied = (
        pd.read_csv(REPO / "data/lock.csv", keep_default_na=False)
        .set_index("pid")
        .ied.reindex(Q["pid"])
        .fillna("")
        .to_numpy()
    )
    g_ = lambda n: (G == n) & K
    J = (
        {
            "All epilepsy v all mimickers": (ep, mim),
            "  drug-free only": (ep & free, mim & free),
            "  epilepsy without discharges": (ep & (ied == "no"), mim),
        }
        | {
            f"{n} v all mimickers": (g_(n), mim)
            for n in ("Generalised tonic-clonic", "Myoclonic (JME)", "Focal, left", "Focal, right")
        }
        | {
            f"{n} v other mimickers": (g_(n), mim & (G != n))
            for n in ("Psychogenic", "Fainting (syncope)", "TIA or metabolic")
        }
        | {
            "Focal (all) v generalised": (
                np.isin(G, ["Focal, left", "Focal, right", "Focal, side not given"]) & K,
                g_("Generalised tonic-clonic"),
            ),
            "Focal left v focal right": (g_("Focal, left"), g_("Focal, right")),
            "JME v other generalised": (g_("Myoclonic (JME)"), g_("Generalised tonic-clonic")),
        }
    )
    D_ = {k: contrast(F, *v) for k, v in J.items()}
    q = fdr(np.stack([v[1] for v in D_.values()]))
    O = []
    pickle.dump(
        (D_, q, {k: (int(v[0].sum()), int(v[1].sum())) for k, v in J.items()}),
        open(REPO / "data/private/brain.pkl", "wb"),
    )
    for n, (k, (d, p)) in enumerate(D_.items()):
        print(f"\n{k}  n {int(J[k][0].sum())} v {int(J[k][1].sum())}")
        for u, m in enumerate(FE):
            s = q[n, u] < 0.05
            O += [
                dict(contrast=k.strip(), feature=m, site=CH[z], effect=d[u, z], q=q[n, u, z])
                for z in range(19)
            ]
            if s.any():
                z = np.argmax(np.abs(d[u]))
                print(
                    f"   {m:42} mean {d[u].mean():+.2f} SD, strongest {CH[z]} {d[u, z]:+.2f}, {s.sum()}/19 sites"
                )
    pd.DataFrame(O).to_csv(REPO / "results/brain_types.csv", index=False)
    D0 = pickle.load(open(REPO / "data/private/decision.pkl", "rb"))[0]["Chiku"].mean(0)
    print("\nwhat Chiku's score follows inside each group (rank correlation, sites averaged)")
    [
        print(
            f"   {m:42}",
            "  ".join(
                f"{n} {'IHBAS' if h == '0' else 'MAX'} {ss.spearmanr(F[i, u].mean(1), D0[i])[0]:+.2f}"
                for n, gg in (("epi", ep), ("mim", mim))
                for h in "01"
                for i in [np.flatnonzero(gg & (c == h))]
            ),
        )
        for u, m in enumerate(FE)
    ]
    A = np.load(D / "feat_S0_hosp.npz")["X"].astype(float)
    from ridge_ import ridge as rg

    for n, (a, b) in {k: J[k] for k in list(J)[-3:]}.items():
        i = np.flatnonzero(a | b)
        Y = a[i].astype(int)
        kk = c[i]
        o = []
        for r in range(5):
            s = np.zeros(len(i))
            for u, v in StratifiedKFold(5, shuffle=True, random_state=r).split(
                i, np.char.add(kk, Y.astype(str))
            ):
                mu, sd, w, b0 = rg(A[i[u]], Y[u], kk[u], r)
                s[v] = (A[i[v]] - mu) / sd @ w
            o.append(s)
        z = lambda J_: np.mean([au(Y[J_], s[J_], kk[J_]) for s in o])
        g = np.random.default_rng(0)
        cells = [np.flatnonzero((kk == h) & (Y == t)) for h in "01" for t in (0, 1)]
        bb = [z(np.concatenate([g.choice(q_, len(q_)) for q_ in cells])) for _ in range(300)]
        print(
            f"Chiku tells {n:28} AUC {z(np.arange(len(i))):.3f} [{np.quantile(bb, .025):.3f}, {np.quantile(bb, .975):.3f}]"
        )
