"""AUC against the length of EEG read. python seq_short.py ENC|bands WORKERS -> short_{enc}.npz [2 forms, 8 lengths, 5, n]"""

from settings import SCRATCH
from seq_core import *
from ridge_ import ridge
from sklearn.metrics import roc_auc_score as auc
from concurrent.futures import ProcessPoolExecutor

KS = (1, 2, 3, 6, 10, 20, 45, 90)
L = np.load(Z / "labels.npz")
y, c, FO = L["y"], L["c"].astype(str), L["fold"]
n = sys.argv[1]


def job(a):
    q, r, f = a
    X = np.load(SCRATCH + f"/tmp_{n}.npy", mmap_mode="r")[q].astype(np.float64)
    tr, te = np.flatnonzero(FO[r] != f), np.flatnonzero(FO[r] == f)
    mu, sd, w, b = ridge(X[tr], y[tr], c[tr], r)
    s = (X[tr] - mu) / sd @ w
    o = [((X[te] - mu) / sd @ w - s.mean()) / s.std()]
    if q == 7:
        o += [
            np.stack(
                [
                    (
                        (np.load(SCRATCH + f"/tmp_{n}.npy", mmap_mode="r")[k][te].astype(np.float64) - mu)
                        / sd
                        @ w
                        - s.mean()
                    )
                    / s.std()
                    for k in range(8)
                ]
            )
        ]
    return q, r, te, o


if __name__ == "__main__":
    t = time.time()
    d = Data("hosp")
    F = []
    if n == "bands":
        fr = torch.fft.rfftfreq(2000, 1 / 200, device=DEV)
        w = torch.hann_window(2000, device=DEV)
        for i in range(len(y)):
            x = d.get(i, slice(None))[0]
            x = x - x.mean(1, keepdim=True)
            p = torch.fft.rfft(x * w).abs() ** 2
            h = torch.stack(
                [
                    torch.log(p[..., (fr >= a) & (fr < b)].mean(-1) + 1e-3)
                    for a, b in ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
                ],
                -1,
            ).flatten(1)
            F.append(torch.stack([h[:k].mean(0) for k in KS]).cpu())
    else:
        m = load(n)
        with torch.no_grad():
            for i in range(len(y)):
                x, k = d.get(i, slice(None))
                h = pool(m.enc(m.front(x, k)[0]).float())
                F.append(torch.stack([h[:k].mean(0) for k in KS]).cpu())
        del m
        torch.cuda.empty_cache()
    np.save(Z / f"tmp_{n}.npy", torch.stack(F, 1).numpy().astype(np.float32))
    print(n, "features", round(time.time() - t), "s", flush=True)
    O = np.zeros((2, 8, 5, len(y)))
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for q, r, te, o in ex.map(job, [(q, r, f) for q in range(8) for r in range(5) for f in range(5)]):
            O[0, q, r, te] = o[0]
            if q == 7:
                O[1][:, r, te] = o[1]
    (Z / f"tmp_{n}.npy").unlink()
    np.savez(Z / f"short_{n}.npz", O=O)
    A = lambda s: np.mean([auc(y[c == h], s[c == h]) for h in ("0", "1")])
    for v, u in enumerate(("trained at that length", "trained on 15 min")):
        print(
            f"{n:6}{u:24}",
            {f"{10 * k}s": round(np.mean([A(s) for s in O[v, q]]), 3) for q, k in enumerate(KS)},
            flush=True,
        )
    print(round(time.time() - t), "s")
