"""Chiku and ten published EEG foundation models on the same 12 windows of each patient. python published.py embed | fit

The features of the published models (data/fm_NAME.npz) come from their public checkpoints, loaded with
eegness/encoders/fm.py of the Chiku repository, https://github.com/jeetblahiri/chiku, in the same patient order.
Those of the 122K Chiku (data/small_windows.npz) come from small.py windows.
"""

import sys, time

if __name__ == "__main__" and sys.argv[1] == "embed":
    from window_embed import *
    import encoders

    RUN = encoders.RUNS
    encoders.REG["chiku_s_muon"] = RUN / "s5_chiku_s_muon_w800k_r0/embed.pt"
    pt = roster()
    m = load("chiku_s_muon").to(DEV)
    t = time.time()
    F = []
    row = []
    with torch.no_grad():
        for i, r in enumerate(pt.recs):
            x, k = patient_windows(r, 12)
            row += [i] * len(x)
            F.append(
                pool(m.enc(m.front(torch.from_numpy(x).to(DEV), torch.from_numpy(k).to(DEV))[0]))
                .float()
                .mean(0)
                .cpu()
                .numpy()
            )
    assert (
        row == json.load(open(REPO / "data/private/fm_windows.json"))["row"]
    ), "not the windows of the published models"
    np.savez(
        REPO / "data/twelve_chiku.npz",
        X=np.stack(F),
        params=sum(p.numel() for p in m.enc.parameters()),
        pid=pt.pid.to_numpy().astype(str),
    )
    print(np.stack(F).shape, round(time.time() - t), "s")
if __name__ == "__main__" and sys.argv[1] == "fit":
    import os

    os.environ["OMP_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
from stronger import *
from decision_ops import FORM
from ridge_ import ridge

MOD = ["pratibha2", "axon", "reve", "eegpt", "labram", "codebrain", "cbramod", "eegdino", "luna", "biot"]


def feat(n):
    """chiku: the 122K encoder with the readout of the system; chiku mean: its average output only; chiku 2.5M: the average output of the larger one"""
    if n == "chiku 2.5M":
        return np.load(REPO / "data/twelve_chiku.npz")["X"][:, :160]
    if n.startswith("chiku"):
        X = np.load(REPO / "data/small_windows.npz")["w12"]
        return X[:, :48] if n == "chiku mean" else X
    return np.load(REPO / f"data/fm_{n}.npz")["X"]


def rd(A, tr, te, r):
    mu, sd, w, q = ridge(A[tr], y[tr], c[tr], r)
    t = (A[tr] - mu) / sd @ w + q
    return ((A[te] - mu) / sd @ w + q - t.mean()) / t.std()


def one(a):
    n, r, f = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    X = Q["X"][:, [QN.index(q) for q in FORM]]
    U, V = imp(X, tr, te)
    go = lambda P, T: z(lr(np.c_[U, P], y[tr], c[tr], 0.03).decision_function(np.c_[V, T]), te)
    if n == "answers":
        return n, r, te, None, go(np.zeros((len(tr), 0)), np.zeros((len(te), 0)))
    A = feat(n).astype(float)
    s = np.zeros(len(tr))
    t = rd(A, tr, te, r)
    for a_, b_ in StratifiedKFold(4, shuffle=True, random_state=r).split(tr, cell(tr, y)):
        s[b_] = rd(A, tr[a_], tr[b_], r)
    return n, r, te, z(t, te), go(*cent(s[:, None], t[:, None], tr, te))


if __name__ == "__main__" and sys.argv[1] == "fit":
    assert (
        np.load(REPO / "data/twelve_chiku.npz")["pid"] == np.array([str(p) for p in Q["pid"]])
    ).all(), "patient order"
    t = time.time()
    N = ["answers", "chiku", "chiku mean", "chiku 2.5M"] + MOD
    R = {}
    with ProcessPoolExecutor(8) as ex:
        for n, r, te, e, j in ex.map(one, [(n, r, f) for n in N for r in range(5) for f in range(5)]):
            for k, v in (("eeg", e), ("with", j)):
                if v is not None:
                    R.setdefault((k, n), np.zeros((5, len(y))))[r, te] = v
    pickle.dump(R, open(REPO / "data/private/published.pkl", "wb"))
    T = []
    m = {k: (bt(R, k, "0").mean(0), bt(R, k, "1").mean(0)) for k in R}
    ci = lambda v: np.quantile(v[1:], (0.025, 0.975))
    for (k, n), (a, b) in m.items():
        q = (a + b) / 2
        w = dict(kind=k, model=n, IHBAS=a[0], MAX=b[0], mean=q[0], lo=ci(q)[0], hi=ci(q)[1])
        for g in ("chiku", "chiku mean"):
            d = sum(m[k, g]) / 2 - q
            w |= {f"{g} minus": d[0], f"{g} lo": ci(d)[0], f"{g} hi": ci(d)[1]}
        T.append(w)
    T = pd.DataFrame(T)
    T.to_csv(REPO / "results/published.csv", index=False)
    print(T.round(3).to_string(index=False))
    print(round(time.time() - t), "s")
