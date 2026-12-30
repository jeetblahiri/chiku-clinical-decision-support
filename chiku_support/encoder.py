"""The frozen Chiku encoder: loads a checkpoint and turns EEG windows into features."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from chiku.models import build

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
CHECKPOINTS = {"2.5M": "chiku_2.5m.pt", "122K": "chiku_122k.pt"}


@lru_cache(maxsize=None)
def load(name="122K"):
    """Return the pretrained encoder in evaluation mode. The decision model needs the 122K version."""
    saved = torch.load(WEIGHTS / CHECKPOINTS[name], map_location="cpu", weights_only=True)
    model = build(saved["arch"], saved["size"], **saved["kw"])
    model.load_state_dict(saved["state"], strict=True)
    return model.float().eval()


def embed(windows, mask, name="122K"):
    """Features of ten-second windows.

    windows: [n, 19, 2000] in microvolts at 200 Hz, sites in the order of ``edf.CH``.
    mask: [19], True where the site was recorded.
    Returns [n, 40 * width]: averages and maxima over the whole scalp and at each site.
    """
    model = load(name)
    x = torch.from_numpy(windows.astype(np.float32))
    m = torch.from_numpy(np.tile(mask, (len(windows), 1)))
    with torch.no_grad():
        h = model.enc(model.front(x, m)[0]).float()  # [n, 19 sites, 40 steps, width]
    parts = [h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)]
    return torch.cat(parts, -1).numpy()
