"""Shared by the scripts that run on the GPU: loading Chiku and embedding every window in time order."""

import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

Z = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Z))
from settings import RUNS as RUN

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from chiku.models import build

ENC = {f"S{r}": f"s5_chiku_s_muon_w800k_r{r}" for r in range(3)} | {
    f"T{r}": f"s4_distill_t2_w400k_r{r}" for r in range(3)
}


def load(n):
    u = n.endswith("u")
    c = torch.load(RUN / ENC[n.rstrip("u")] / "embed.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(1000)
    m = build(c["arch"], c["size"], **c["kw"])
    if not u:
        m.load_state_dict(c["state"], strict=True)
    return m.to(DEV).eval()


def pool(h):
    return torch.cat([h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)], -1)


class Data:
    def __init__(s, n):
        s.X = np.load(Z / f"{n}.npy", mmap_mode="r")
        m = np.load(Z / f"{n}_meta.npz")
        s.n, s.mask = m["n"], m["mask"]
        s.ok = np.flatnonzero(s.n > 0)

    def get(s, i, w):
        x = torch.from_numpy(s.X[i][w].astype(np.float32) / 10).to(DEV, non_blocking=True)
        return x, torch.from_numpy(np.tile(s.mask[i], (len(x), 1))).to(DEV)
