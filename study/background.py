"""Background statistics of Chiku's latent field, per patient and layer. python background.py ENCODER dev|lock"""

import sys, time
from finetune2 import *

IU = np.triu_indices(19, 1)
FU = np.triu_indices(48)
LAGS = (1, 2, 4, 8, 16)


def logm(C):
    w, V = torch.linalg.eigh(C)
    return (V * w.clamp(min=1e-6).log()[..., None, :]) @ V.transpose(-1, -2)


def stats(h):
    """h [windows, 19, 40, 48] latent tokens of one patient -> dict of vectors"""
    n = len(h)
    m = h.mean(2)
    g = torch.cat([m, h.amax(2)], -1)
    o = dict(mean=torch.cat([g.mean((0, 1)), g.mean(0).flatten()]))
    c = h - m[:, :, None]
    sd = c.pow(2).mean(2).sqrt()
    o["variability"] = torch.cat(
        [sd.mean((0, 1)), m.mean(1).std(0), sd.mean(1).std(0), sd.mean((0, 2)), m.std(0).mean(-1)]
    )
    v = c / (c.pow(2).mean((0, 1, 2), keepdim=True).sqrt() + 1e-6)
    G = torch.einsum("wspd,wtpd->st", v, v)
    d = G.diagonal().sqrt()
    o["coupling"] = torch.atanh((G / d[:, None] / d[None]).clamp(-0.999, 0.999))[IU]
    F_ = torch.einsum("wspd,wspe->de", v, v) / (n * 19 * 40)
    o["covariance"] = (logm(F_.cpu() + 1e-3 * torch.eye(48)))[FU]
    a0 = v.pow(2).mean((0, 1, 2))
    o["persistence"] = torch.cat([(v[:, :, k:] * v[:, :, :-k]).mean((0, 1, 2)) / a0 for k in LAGS])
    return {k: x.float().cpu().numpy() for k, x in o.items()}


if __name__ == "__main__":
    name, part = sys.argv[1], sys.argv[2]
    pt = cohort2("union").merge(pd.read_csv(REPO / "data/lock.csv")[["pid", "lock"]], on="pid")
    pt = pt[pt.lock == (part == "lock")].reset_index(drop=True)
    m = load(name).to(DEV)
    t = time.time()
    O = {}
    with torch.no_grad():
        for p in pt.itertuples():
            W = np.concatenate([np.load(REPO / f"data/windows/{r}.npy") for r in p.recs])
            K = np.concatenate([np.tile(windows.idx[r]["mask"], (windows.idx[r]["n"], 1)) for r in p.recs])
            j = np.linspace(0, len(W) - 1, min(60, len(W))).round().astype(int)
            h, L = m.enc(
                m.front(torch.from_numpy(W[j].astype(np.float32)).to(DEV), torch.from_numpy(K[j]).to(DEV))[0],
                layers=True,
            )
            for l, u in enumerate(L[:-1] + [h]):
                for k, x in stats(u).items():
                    O.setdefault(f"{k}{l + 1}", []).append(x)
    np.savez(
        REPO / f"data/background_{name}_{part}.npz",
        pid=pt.pid.to_numpy().astype(str),
        **{k: np.nan_to_num(np.stack(v)) for k, v in O.items()},
    )
    print(
        name, part, len(pt), {k: v[0].shape[0] for k, v in O.items()}, round(time.time() - t), "s", flush=True
    )
