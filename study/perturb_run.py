"""For the 122K Chiku, on this Mac. Held-out score of every patient under each change to the signal, and exact site shares.
Ten windows per patient. python perturb_run.py -> data/private/perturb_out.npz"""

import sys, time, torch
from concurrent.futures import ProcessPoolExecutor
from site_eval import *
from ridge_ import ridge
import encoders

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
REG = dict(
    frontal=range(0, 7),
    temporal=(7, 11, 12, 16),
    central=(8, 9, 10),
    parietal=(13, 14, 15),
    occipital=(17, 18),
    left=(0, 2, 3, 7, 8, 12, 13, 17),
    right=(1, 6, 5, 11, 10, 16, 15, 18),
)
BD = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30))
dev = torch.device("mps")
fr = torch.fft.rfftfreq(2000, 1 / 200).to(dev)


def w(a):
    """readout learned on whole recordings of the training patients, on the scale of their scores"""
    r, f = a
    X = np.load(REPO / "data/site/feat_T0_hosp.npz")["X"].astype(float)
    i = np.flatnonzero(FO[r] != f)
    mu, sd, v, q = ridge(X[i], y[i], c[i], r)
    v = v / sd
    b = q - mu @ v
    s = (X[i] @ v + b).std()
    return r, f, v / s, b / s


def gain(x, a, b, g):
    f = torch.fft.rfft(x)
    q = ((fr >= a) & (fr < b)).float() * (g - 1) + 1
    return torch.fft.irfft(f * q, n=2000)


def phase(x, same, seed):
    f = torch.fft.rfft(x)
    G = torch.Generator().manual_seed(seed)
    p = torch.rand(len(x), 1 if same else 19, f.shape[-1], generator=G) * 2 * torch.pi
    p[..., 0] = 0
    p[..., -1] = 0
    return torch.fft.irfft(f * torch.exp(1j * p).to(dev), n=2000)


COND = (
    {"as recorded": lambda x, i: x}
    | {f"{b} x{g}": (lambda x, i, v=v, g=g: gain(x, *v, g)) for b, v in BD.items() for g in (0.5, 1.5)}
    | {f"all x{g}": (lambda x, i, g=g: x * g) for g in (0.8, 1.25)}
    | {
        "phases shifted, sites together": lambda x, i: phase(x, True, i),
        "phases shifted, sites apart": lambda x, i: phase(x, False, i + 10**6),
    }
    | {f"hide {r}": (lambda x, i: x) for r in REG}
)
if __name__ == "__main__":
    t = time.time()
    m = encoders.load("tuh_distill_r0").float().to(dev).eval()
    X = np.load(S / "hosp.npy", mmap_mode="r")
    M = np.load(S / "hosp_meta.npz")["mask"]
    N = len(X)
    D_ = m.enc.norm.normalized_shape[0]
    n1, n2 = 2 * D_, 21 * D_
    W_, B_ = np.zeros((5, 5, 40 * D_), np.float32), np.zeros((5, 5), np.float32)
    with ProcessPoolExecutor(3) as ex:
        for r, f, v, b in ex.map(w, [(r, f) for r in range(5) for f in range(5)]):
            W_[r, f], B_[r, f] = v, b
    R = {n: np.zeros((5, N), np.float32) for n in COND}
    Sm, Sx = np.zeros((5, N, 19), np.float32), np.zeros((5, N, 19), np.float32)
    step = 24
    with torch.no_grad():
        for a in range(0, N, step):
            i = np.arange(a, min(a + step, N))
            n = len(i)
            x0 = (
                torch.tensor(np.stack([X[j][4::9] for j in i]).reshape(-1, 19, 2000), device=dev).float() / 10
            )
            k0 = np.repeat(M[i], 10, 0)
            for name, fn in COND.items():
                k = k0.copy()
                if name.startswith("hide "):
                    k[:, list(REG[name[5:]])] = 0
                h = m.enc(m.front(fn(x0, a), torch.tensor(k, device=dev))[0]).float().cpu()
                mt, xt = h.mean(2), h.amax(2)
                g1, (g2, arg) = mt.mean(1), xt.max(1)
                F = torch.cat([g1, g2, mt.flatten(1), xt.flatten(1)], -1).view(n, 10, -1).mean(1).numpy()
                for r in range(5):
                    R[name][r, i] = (F * W_[r, FO[r][i]]).sum(-1) + B_[r, FO[r][i]]
                if name == "as recorded":
                    one = torch.zeros(n * 10, 19, D_).scatter_(1, arg[:, None], g2[:, None])
                    q = lambda v: v.view(n, 10, 19, D_).mean(1).numpy()
                    mm, xx, oo = q(mt), q(xt), q(one)
                    for r in range(5):
                        v = W_[r, FO[r][i]]
                        Sm[r, i] = (mm / 19 * v[:, None, :D_]).sum(-1) + (
                            mm * v[:, n1:n2].reshape(n, 19, D_)
                        ).sum(-1)
                        Sx[r, i] = (oo * v[:, None, D_:n1]).sum(-1) + (xx * v[:, n2:].reshape(n, 19, D_)).sum(
                            -1
                        )
    print(
        "patients",
        N,
        "conditions",
        len(COND),
        "site shares add up to the score within",
        np.abs(Sm.sum(-1) + Sx.sum(-1) + np.stack([B_[r, FO[r]] for r in range(5)]) - R["as recorded"]).max(),
        "|",
        round(time.time() - t),
        "s",
    )
    np.savez(
        REPO / "data/private/perturb_out.npz",
        names=np.array(list(COND)),
        R=np.stack(list(R.values())),
        Sm=Sm,
        Sx=Sx,
    )
