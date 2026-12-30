"""Clinical background panel per patient from the raw windows. data/panel.npz. python panel.py"""

from window_embed import *
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import welch, hilbert, butter, sosfiltfilt

windows.idx |= json.load(open(REPO / "data/lock2_index.json"))  # spawned workers need it too
POST, FRONT, L, R = (
    [12, 13, 14, 15, 16, 17, 18],
    [0, 1, 2, 3, 4, 5, 6],
    [0, 2, 3, 7, 8, 12, 13, 17],
    [1, 6, 5, 11, 10, 16, 15, 18],
)
SOS = {
    b: butter(3, f, btype="band", fs=200, output="sos")
    for b, f in dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30)).items()
}


def patient_panel(recs):
    x, k = patient_windows(recs)
    x = x - x.mean(1, keepdims=True)
    f, p = welch(x, 200, nperseg=800, axis=-1)
    lp = np.log(p + 1e-6)
    b = {
        n: np.log(p[..., (f >= lo) & (f < hi)].mean(-1) + 1e-6)
        for n, (lo, hi) in dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30)).items()
    }
    o = {}
    m = ((f >= 2) & (f < 6)) | ((f > 14) & (f < 40))
    m &= abs(f - 25) > 0.0
    lf = np.log(f[m])
    A = np.stack([np.ones(m.sum()), lf], 1)
    H = np.linalg.pinv(A)
    co = np.einsum("km,wcm->wck", H, lp[..., m])
    o["aperiodic slope"] = co[..., 1]
    o["aperiodic offset"] = co[..., 0]
    q = (f >= 6) & (f <= 13)
    fit = co[..., :1] + co[..., 1:] * np.log(f[q])
    res = np.maximum(lp[..., q] - fit, 0) + 1e-6
    o["peak height"] = res.max(-1)
    o["dominant frequency"] = (res * f[q]).sum(-1) / res.sum(-1)
    o["alpha/theta"] = b["alpha"] - b["theta"]
    o["theta over trend"] = (
        lp[..., (f >= 4) & (f < 8)] - (co[..., :1] + co[..., 1:] * np.log(f[(f >= 4) & (f < 8)]))
    ).mean(-1)
    s = p[..., (f >= 1) & (f < 30)]
    s = s / s.sum(-1, keepdims=True)
    o["spectral entropy"] = -(s * np.log(s + 1e-12)).sum(-1)
    W = [np.concatenate([v for v in o.values()], 1)]
    g = (
        [b[n][:, POST].mean(1) - b[n][:, FRONT].mean(1) for n in b]
        + [np.abs(b[n][:, L] - b[n][:, R]).mean(1) for n in b]
        + [(b[n][:, L] - b[n][:, R]) for n in ("theta", "alpha")]
    )
    W.append(np.concatenate([v[:, None] if v.ndim == 1 else v for v in g], 1))
    C = []
    for n in ("theta", "alpha"):
        z = hilbert(sosfiltfilt(SOS[n], x, axis=-1), axis=-1)[..., 100:-100:4]
        im = np.einsum("wit,wjt->wij", z.real, z.imag) - np.einsum("wit,wjt->wij", z.imag, z.real)
        u = z / np.abs(z)
        pl = np.abs(np.imag(np.einsum("wit,wjt->wij", u, u.conj()))) / u.shape[-1]
        iu = np.triu_indices(19, 1)
        C += [pl[:, iu[0], iu[1]].mean(0), pl.mean((0, 2)), [pl[:, iu[0], iu[1]].mean()]]
        e = np.abs(z)
        e = e - e.mean(-1, keepdims=True)
        v = (e**2).mean(-1) + 1e-9
        W.append(np.stack([((e[..., h:] * e[..., :-h]).mean(-1) / v).mean(1) for h in (25, 50, 100)], 1))
        W.append(np.log(np.abs(z)).std(-1))
    M = np.concatenate(W, 1)
    return np.concatenate([M.mean(0), M.std(0)]), np.concatenate([np.ravel(v) for v in C])


if __name__ == "__main__":
    pt = roster()
    t = time.time()
    with ProcessPoolExecutor(7) as ex:
        E = list(ex.map(patient_panel, pt.recs, chunksize=8))
    A, B = np.nan_to_num(np.stack([e[0] for e in E])), np.nan_to_num(np.stack([e[1] for e in E]))
    np.savez(REPO / "data/panel.npz", pid=pt.pid.to_numpy().astype(str), panel=A, lag=B)
    print(A.shape, B.shape, round(time.time() - t), "s")
