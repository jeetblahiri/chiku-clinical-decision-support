"""Changes to the signal, on the GPU. python perturb_gpu.py -> perturb_out.npz: held-out score of every patient under each change, and exact site shares."""

import lzma, sys, time, tarfile, numpy as np, torch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

D = Path(__file__).resolve().parent
tarfile.open(D / "code.tgz").extractall(D, filter="data")
sys.path.insert(0, str(D / "chiku"))
from chiku.models import build


def load(k):
    a = (
        np.frombuffer(lzma.decompress((D / f"w{k}.xz").read_bytes()), np.uint8)
        .reshape(2, -1)
        .T.copy()
        .view("<i2")
        .reshape(-1, 10, 19, 2000)
    )
    return np.cumsum(a, -1, dtype=np.int16)


with ThreadPoolExecutor(12) as ex:
    P = list(ex.map(load, range(12)))
N = sum(map(len, P))
X = np.empty((N, 10, 19, 2000), np.int16)
for k, p in enumerate(P):
    X[k::12] = p
z = np.load(D / "weights.npz")
fold, M = z["fold"], z["mask"]
dev = "cuda"
W, B = torch.tensor(z["W"], device=dev), torch.tensor(z["B"], device=dev, dtype=torch.float32)
c = torch.load(D / "embed.pt", map_location="cpu", weights_only=False)
m = build(c["arch"], c["size"], **c["kw"])
m.load_state_dict(c["state"], strict=True)
m = m.float().eval().to(dev)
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
fr = torch.fft.rfftfreq(2000, 1 / 200).to(dev)
BD = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30))


def gain(x, a, b, g):
    f = torch.fft.rfft(x)
    q = (fr >= a) & (fr < b)
    f[..., q] *= g
    return torch.fft.irfft(f, n=2000)


def phase(x, same, seed):
    f = torch.fft.rfft(x)
    G = torch.Generator(dev).manual_seed(seed)
    p = torch.rand(len(x), 1 if same else 19, f.shape[-1], generator=G, device=dev) * 2 * torch.pi
    p[..., 0] = 0
    p[..., -1] = 0
    return torch.fft.irfft(f * torch.exp(1j * p), n=2000)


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


@torch.no_grad()
def feats(x, k):
    return m.enc(m.front(x, k)[0]).float()


R = {n: np.zeros((5, N), np.float32) for n in COND}
Sm, Sx = np.zeros((5, N, 19), np.float32), np.zeros((5, N, 19), np.float32)
FM = np.zeros((N, 320), np.float32)
t = time.time()
step = 24
for a in range(0, N, step):
    i = np.arange(a, min(a + step, N))
    n = len(i)
    x0 = torch.tensor(X[i].reshape(-1, 19, 2000), device=dev).float() / 10
    k0 = torch.tensor(np.repeat(M[i], 10, 0), device=dev)
    for name, fn in COND.items():
        k = k0.clone()
        if name.startswith("hide "):
            k[:, list(REG[name[5:]])] = 0
        h = feats(fn(x0, a), k)
        mt, xt = h.mean(2), h.amax(2)
        g1, (g2, arg) = mt.mean(1), xt.max(1)
        F = torch.cat([g1, g2, mt.flatten(1), xt.flatten(1)], -1).view(n, 10, -1).mean(1)
        for r in range(5):
            f = torch.tensor(fold[r][i], device=dev).long()
            R[name][r, i] = ((F * W[r, f]).sum(-1) + B[r, f]).cpu().numpy()
        if name == "as recorded":
            one = torch.zeros(n * 10, 19, 160, device=dev).scatter_(1, arg[:, None], g2[:, None])
            s1 = (mt / 19).view(n, 10, 19, 160).mean(1), mt.view(n, 10, 19, 160).mean(1)
            s2 = one.view(n, 10, 19, 160).mean(1), xt.view(n, 10, 19, 160).mean(1)
            for r in range(5):
                f = torch.tensor(fold[r][i], device=dev).long()
                w = W[r, f]
                wm, wx, sm, sx = (
                    w[:, :160],
                    w[:, 160:320],
                    w[:, 320:3360].view(n, 19, 160),
                    w[:, 3360:].view(n, 19, 160),
                )
                Sm[r, i] = ((s1[0] * wm[:, None]).sum(-1) + (s1[1] * sm).sum(-1)).cpu().numpy()
                Sx[r, i] = ((s2[0] * wx[:, None]).sum(-1) + (s2[1] * sx).sum(-1)).cpu().numpy()
chk = np.abs(
    Sm.sum(-1) + Sx.sum(-1) + np.stack([z["B"][r, fold[r]] for r in range(5)]) - R["as recorded"]
).max()
print(
    "patients",
    N,
    "conditions",
    len(COND),
    "site shares add up to the score within",
    chk,
    "| s",
    round(time.time() - t),
)
np.savez(D / "perturb_out.npz", names=np.array(list(COND)), R=np.stack(list(R.values())), Sm=Sm, Sx=Sx)
