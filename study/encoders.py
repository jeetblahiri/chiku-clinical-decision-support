"""Encoder registry. TUH-only encoders never saw a hospital recording; exposed ones saw IHBAS, Max and Medicade unlabelled."""

import sys
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from settings import RUNS
from chiku.models import build  # noqa: E402

REG = {f"tuh_distill_r{r}": RUNS / f"s4_distill_t2_w400k_r{r}/embed.pt" for r in range(3)}
REG |= {f"tuh_direct_r{r}": RUNS / f"s4_best_t2_w400k_r{r}/embed.pt" for r in range(3)}
REG |= {f"exposed_distill_r{r}": RUNS / f"v2_msd4_distill_t2_w400k_r{r}/embed.pt" for r in range(3)}
REG |= {f"random_r{r}": r for r in range(3)}


def load(name):
    if name.startswith("tuab_"):  # stage 1: base encoder further trained on public TUAB
        c = torch.load(REPO / f"data/stage1_{name[5:]}.pt", map_location="cpu", weights_only=False)
        m = load(c["base"])
        m.enc.load_state_dict(c["enc"])
        return m.eval()
    src = REG[name]
    c = torch.load(
        REG["tuh_distill_r0"] if isinstance(src, int) else src, map_location="cpu", weights_only=False
    )
    if isinstance(src, int):
        torch.manual_seed(1000 + src)
    m = build(c["arch"], c["size"], **c["kw"])
    if not isinstance(src, int):
        m.load_state_dict(c["state"], strict=True)
    return m.eval()
