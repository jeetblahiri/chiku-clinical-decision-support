"""Mean Chiku features of the MAX patients on this Mac, so patients and healthy controls share code and machine. python healthy_t0.py T0|S0 -> data/private/healthy/feat_*_max.npz"""

import sys, time, numpy as np, torch
from site_eval import *

sys.path.insert(0, str(REPO))
from settings import RUNS
from chiku.models import build

D_ = torch.device("mps")
q = torch.load(
    RUNS / f"{dict(T0='s4_distill_t2_w400k_r0', S0='s5_chiku_s_muon_w800k_r0')[sys.argv[1]]}/embed.pt",
    map_location="cpu",
    weights_only=False,
)
m = build(q["arch"], q["size"], **q["kw"])
m.load_state_dict(q["state"], strict=True)
m = m.float().to(D_).eval()
X = np.load(S / "hosp.npy", mmap_mode="r")
M = np.load(S / "hosp_meta.npz")["mask"]
ix = np.flatnonzero((c == "1") & K)
o = []
t = time.time()
with torch.no_grad():
    for i in ix:
        h = m.enc(
            m.front(
                torch.from_numpy(X[i].astype(np.float32) / 10).to(D_),
                torch.from_numpy(np.tile(M[i], (90, 1))).to(D_),
            )[0]
        ).float()
        o.append(
            torch.cat([h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)], -1)
            .mean(0)
            .cpu()
            .numpy()
        )
np.savez(REPO / f"data/private/healthy/feat_{sys.argv[1]}_max.npz", ix=ix, X=np.stack(o))
print(np.stack(o).shape, round(time.time() - t), "s")
if sys.argv[1] == "S0":
    r = np.load(REPO / "data/site/feat_S0_hosp.npz")["X"][ix]
    d = np.abs(np.stack(o) - r)
    print(
        "against the server's: largest",
        d.max().round(3),
        "median",
        np.median(d),
        "feature spread between patients",
        r.std(0).mean().round(3),
        "correlation",
        np.corrcoef(np.stack(o).ravel(), r.ravel())[0, 1],
    )
