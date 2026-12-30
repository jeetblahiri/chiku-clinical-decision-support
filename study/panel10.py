"""The background panel and Chiku from the same first 10 s and 30 s. python panel10.py"""

from stronger import *
from decision_ops import FORM
import panel as PN_
from ridge_ import ridge


def one10(a):
    i, k = a
    x = np.load(S / "hosp.npy", mmap_mode="r")[i, :k].astype(np.float32) / 10
    M = np.tile(np.load(S / "hosp_meta.npz")["mask"][i], (k, 1))
    PN_.patient_windows = lambda _: (x, M)
    p, l = PN_.patient_panel(None)
    return np.nan_to_num(np.r_[p[: len(p) // 2] if k == 1 else p, l])


def rd(A, tr, te, r):
    mu, sd, w, q = ridge(A[tr], y[tr], c[tr], r)
    t = (A[tr] - mu) / sd @ w + q
    return ((A[te] - mu) / sd @ w + q - t.mean()) / t.std()


def j10(a):
    r, f, k = a
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    A = np.load(REPO / f"data/private/panel_{k}.npy").astype(float)
    s = np.zeros(len(tr))
    X = Q["X"][:, [QN.index(q) for q in FORM]]
    for a_, b_ in StratifiedKFold(4, shuffle=True, random_state=r).split(tr, cell(tr, y)):
        s[b_] = rd(A, tr[a_], tr[b_], r)
    t = rd(A, tr, te, r)
    e = eeg(r, f, tr, te, k)
    o = {"panel": z(t, te), "Chiku": z(e[1], te)}
    n0 = np.zeros((len(tr), 0)), np.zeros((len(te), 0))
    for n, (P, T) in {
        "8 questions": n0,
        "8 questions + panel": (s[:, None], t[:, None]),
        "8 questions + Chiku": (e[0][:, None], e[1][:, None]),
        "8 questions + Chiku + panel": (np.c_[e[0], s], np.c_[e[1], t]),
    }.items():
        if P.shape[1]:
            P, T = cent(P, T, tr, te)
        U, V = imp(X, tr, te)
        o[n] = z(lr(np.c_[U, P], y[tr], c[tr], 0.03).decision_function(np.c_[V, T]), te)
    return r, te, k, o


if __name__ == "__main__":
    R = {}
    with ProcessPoolExecutor(5) as ex:
        for k in (1, 3):
            np.save(
                REPO / f"data/private/panel_{k}.npy",
                np.stack(list(ex.map(one10, [(i, k) for i in range(len(y))], chunksize=20))),
            )
        for r, te, k, o in ex.map(j10, [(r, f, k) for k in (1, 3) for r in range(5) for f in range(5)]):
            for n, v in o.items():
                R.setdefault((k, n), np.zeros((5, len(y))))[r, te] = v
    for q in R:
        b = {h: bt(R, q, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        print(
            f"{q[0] * 10:3} s {q[1]:30} IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} [{np.quantile(m[1:], .025):.3f}, {np.quantile(m[1:], .975):.3f}]"
        )
    for k in (1, 3):
        diff(R, (k, "Chiku"), (k, "panel"), f"{k * 10} s: Chiku v panel, EEG alone")
        diff(
            R,
            (k, "8 questions + Chiku"),
            (k, "8 questions + panel"),
            f"{k * 10} s: 8 questions + Chiku v + panel",
        )
        diff(
            R,
            (k, "8 questions + Chiku + panel"),
            (k, "8 questions + panel"),
            f"{k * 10} s: Chiku on top of questions + panel",
        )
