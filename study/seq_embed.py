"""Embed all windows in order. python seq_embed.py ENC...  -> feat_{enc}_{set}.npz: X patient mean, seq [n,90,256] public PCA, dyn stats inputs"""

from seq_core import *

if __name__ == "__main__":
    for n in sys.argv[1:]:
        t = time.time()
        m = load(n)
        A = {}
        for s in ("tuep", "hosp"):
            d = Data(s)
            O = None
            good = set(d.ok.tolist())
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                for i in d.ok:
                    x, k = d.get(i, slice(None))
                    h = pool(m.enc(m.front(x, k)[0]).float())
                    if O is None:
                        O = torch.zeros((len(d.X), 90, h.shape[1]), dtype=torch.float16)
                    O[i] = h.half().cpu()
            A[s] = O
            print(n, s, tuple(O.shape), round(time.time() - t), "s", flush=True)
        ok = Data("tuep").ok
        V = A["tuep"][ok][:, ::3].flatten(0, 1).float().to(DEV)
        mu, sd = V.mean(0), V.std(0) + 1e-5
        torch.manual_seed(0)
        _, S, W = torch.pca_lowrank(((V - mu) / sd).clamp(-8, 8), 256, center=False, niter=4)
        sc = S / len(V) ** 0.5
        print("  public components keep", round(float((sc**2).sum() / V.shape[1]), 3), "of variance")
        for s, O in A.items():
            q = torch.stack([(((o.float().to(DEV) - mu) / sd).clamp(-8, 8) @ W / sc).cpu() for o in O])
            np.savez(Z / f"feat_{n}_{s}.npz", X=O.float().mean(1).numpy(), seq=q.half().numpy())
