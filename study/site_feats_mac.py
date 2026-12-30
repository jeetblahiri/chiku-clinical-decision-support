"""Frozen features of the hospital-adapted encoders on this Mac (same windows). python site_feats_mac.py NAME [first N patients, timing]"""

import sys, time, numpy as np, torch
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from settings import RUNS
from chiku.models import build

D = torch.device("mps")
n = sys.argv[1]
f = RUNS / "s5_chiku_s_muon_w800k_r0/embed.pt" if n == "S0" else REPO / f"data/site/{n}/embed.pt"
c = torch.load(f, map_location="cpu", weights_only=False)
m = build(c["arch"], c["size"], **c["kw"])
m.load_state_dict(c["state"], strict=True)
m = m.float().to(D).eval()
S = REPO / "data/private/seq"
X = np.load(S / "hosp.npy", mmap_mode="r")
K = np.load(S / "hosp_meta.npz")["mask"]
N = int(sys.argv[2]) if len(sys.argv) > 2 else len(X)
t = time.time()
O = []
with torch.no_grad():
    for i in range(N):
        x = torch.from_numpy(X[i].astype(np.float32) / 10).to(D)
        k = torch.from_numpy(np.tile(K[i], (90, 1))).to(D)
        h = m.enc(m.front(x, k)[0]).float()
        O.append(
            torch.cat([h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)], -1)
            .mean(0)
            .cpu()
        )
O = torch.stack(O).numpy()
print(n, O.shape, round(time.time() - t), "s")
if N == len(X):
    np.savez(REPO / f"data/site/feat_{n}_hosp.npz", X=O)
elif n == "S0":
    r = np.load(REPO / "data/site/feat_S0_hosp.npz")["X"][:N]
    print(
        "largest difference from the server's features", np.abs(O - r).max(), "typical size", np.abs(r).mean()
    )
