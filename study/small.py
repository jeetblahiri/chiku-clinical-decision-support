"""The 122K Chiku of the system against the 2.5M one, in every part of it. python small.py windows | whole | fit"""

import sys, time

A = sys.argv[1] if __name__ == "__main__" else ""
t0 = time.time()
if A == "windows":
    from window_embed import *

    pt = roster()
    m = load("tuh_distill_r0").to(DEV)
    F = {12: [], 30: []}
    with torch.no_grad():
        for r in pt.recs:
            for n in F:
                x, k = patient_windows(r, n)
                F[n].append(
                    pool(m.enc(m.front(torch.from_numpy(x).to(DEV), torch.from_numpy(k).to(DEV))[0]))
                    .float()
                    .mean(0)
                    .cpu()
                    .numpy()
                )
    np.savez(
        REPO / "data/small_windows.npz",
        w12=np.stack(F[12]),
        w30=np.stack(F[30]),
        pid=pt.pid.to_numpy().astype(str),
    )
    print("windows", len(pt), round(time.time() - t0), "s")
if A == "whole":
    import numpy as np, torch
    from pathlib import Path
    import encoders

    REPO = Path(__file__).resolve().parents[1]
    S = REPO / "data/private/seq"
    D = torch.device("mps")
    m = encoders.load("tuh_distill_r0").float().to(D).eval()
    X = np.load(S / "hosp.npy", mmap_mode="r")
    K = np.load(S / "hosp_meta.npz")["mask"]
    W, F = [], []
    with torch.no_grad():
        for i in range(len(X)):
            h = m.enc(
                m.front(
                    torch.from_numpy(X[i].astype(np.float32) / 10).to(D),
                    torch.from_numpy(np.tile(K[i], (90, 1))).to(D),
                )[0]
            ).float()
            f = (
                torch.cat([h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)], -1)
                .cpu()
                .numpy()
            )
            W.append(f.mean(0))
            F.append(f[0])
    np.savez(REPO / "data/small_whole.npz", whole=np.stack(W), first=np.stack(F))
    print("whole", len(X), round(time.time() - t0), "s")
import os

for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
if A in ("fit", ""):
    from published import *
    import fit_tool as bm
    from chiku_support import decision as model

    SW = np.load(REPO / "data/small_windows.npz")

    def system(a):
        n, r, f = a
        F = bm.blocks()
        if n == "2.5M":
            F |= dict(
                chiku=np.load(REPO / "data/size_chiku_s_muon.npz")["X"],
                whole=np.load(REPO / "data/site/feat_S0_hosp.npz")["X"],
                first=np.load(REPO / "data/private/first_window.npy"),
            )
        tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
        P = bm.fit(bm.X[tr], {k: v[tr] for k, v in F.items()}, y[tr], c[tr], r)
        return (
            n,
            r,
            te,
            {
                arm: [
                    model.predict(P, bm.X[i], {k: F[k][i] for k in model.MODES[arm]}, c[i], arm)["score"]
                    for i in te
                ]
                for arm in model.MODES
            },
        )

    X12 = {
        "122K 12w mean": lambda: SW["w12"][:, :48],
        "122K 12w": lambda: SW["w12"],
        "122K 30w": lambda: SW["w30"],
        "2.5M 30w": lambda: np.load(REPO / "data/size_chiku_s_muon.npz")["X"],
        "279K 30w": lambda: np.load(REPO / "data/size_chiku_t3_distill.npz")["X"],
        "2.5M 12w mean": lambda: np.load(REPO / "data/twelve_chiku.npz")["X"][:, :160],
        "2.5M 12w": lambda: np.load(REPO / "data/twelve_chiku.npz")["X"],
    }

    def two(a):
        """EEG alone, with 8 answers, with all answers"""
        n, r, f = a
        tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
        G = X12[n]().astype(float)
        s = np.zeros(len(tr))
        t = rd(G, tr, te, r)
        for a_, b_ in StratifiedKFold(4, shuffle=True, random_state=r).split(tr, cell(tr, y)):
            s[b_] = rd(G, tr[a_], tr[b_], r)
        o = {"alone": z(t, te)}
        E, Et = cent(s[:, None], t[:, None], tr, te)
        for q, J in (("8 answers", [QN.index(v) for v in FORM]), ("all answers", list(range(len(QN))))):
            U, V = imp(Q["X"][:, J], tr, te)
            o[q] = z(lr(np.c_[U, E], y[tr], c[tr], 0.03).decision_function(np.c_[V, Et]), te)
        return n, r, te, o


if A == "fit":
    assert (SW["pid"] == np.array([str(p) for p in Q["pid"]])).all()
    R = {}
    J = [(r, f) for r in range(5) for f in range(5)]
    with ProcessPoolExecutor(8) as ex:
        a1 = ex.map(system, [(n, *j) for n in ("2.5M", "122K") for j in J])
        a2 = ex.map(two, [(n, *j) for n in X12 for j in J])
        for it in (a1, a2):
            for n, r, te, o in it:
                for k, v in o.items():
                    R.setdefault((n, k), np.zeros((5, len(y))))[r, te] = v
    pickle.dump(R, open(REPO / "data/private/small.pkl", "wb"))
    m = {k: (bt(R, k, "0").mean(0), bt(R, k, "1").mean(0)) for k in R}
    ci = lambda v: tuple(np.quantile(v[1:], (0.025, 0.975)).round(3))
    T = []
    for k, (a, b) in m.items():
        q = (a + b) / 2
        T.append(dict(model=k[0], arm=k[1], IHBAS=a[0], MAX=b[0], mean=q[0], lo=ci(q)[0], hi=ci(q)[1]))
        print(f"{k[0]:14}{k[1]:12} {a[0]:.3f} {b[0]:.3f} {q[0]:.3f} {ci(q)}")
    pd.DataFrame(T).to_csv(REPO / "results/small.csv", index=False)
    D = lambda a, b: print(
        f"{str(a):34} - {str(b):34}",
        round((sum(m[a]) / 2 - sum(m[b]) / 2)[0], 4),
        np.quantile((sum(m[a]) / 2 - sum(m[b]) / 2)[1:], (0.025, 0.975)).round(4),
        "partitions up",
        int((((bt(R, a, "0") + bt(R, a, "1")) - (bt(R, b, "0") + bt(R, b, "1")))[:, 0] > 0).sum()),
    )
    for k in ("full", "quick"):
        D(("122K", k), ("2.5M", k))
    for w in ("12w mean", "12w", "30w"):
        for k in ("alone", "8 answers", "all answers"):
            D((f"122K {w}", k), (f"2.5M {w}", k))
    st = pickle.load(open(REPO / "data/private/published.pkl", "rb"))
    print(
        "same numbers as the published comparison:",
        np.allclose(st["with", "chiku mean"], R["122K 12w mean", "8 answers"], atol=1e-6),
    )
    print(round(time.time() - t0), "s")
