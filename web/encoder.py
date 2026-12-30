"""Browser version of ``chiku_support/encoder.py``. The build puts this file in its place.

PyTorch does not run in a browser. The fixed front end of Chiku (``chiku/physics.py``) is repeated here in
NumPy, and the network itself is run by ONNX Runtime in ``worker.js``.
"""

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
FS, SCALE, ORDER = 200, 20.0, 10


def _operators(mask, noise=0.02):
    """Recorded channels -> potential and surface Laplacian at the 19 sites, as in ``FieldOperator``."""
    with np.load(WEIGHTS / "field.npz") as z:
        Y, degree = z["harmonics"], z["degree"]
    power = degree * (degree + 1)
    centre = np.eye(19) - 1 / 19
    prior = 1 / power
    prior = prior / np.mean(np.diag(centre @ Y @ np.diag(prior) @ Y.T @ centre))
    found = np.flatnonzero(mask)
    M = (np.eye(len(found)) - 1 / len(found)) @ Y[found]
    gram = M @ np.diag(prior) @ M.T + noise * np.eye(len(found))
    solve = np.diag(prior) @ M.T @ np.linalg.inv(gram)
    potential, laplacian = np.zeros((19, 19)), np.zeros((19, 19))
    potential[:, found] = Y @ solve
    laplacian[:, found] = Y @ np.diag(-power) @ solve / 6.0
    return potential, laplacian


def _bandlimit(x, lo=0.5, hi=45.0):
    f = np.fft.rfftfreq(x.shape[-1], 1 / FS)
    ramp = lambda centre, half: np.pi * np.clip((f - (centre - half)) / (2 * half), 0, 1)
    w = (0.5 - 0.5 * np.cos(ramp(lo, 0.25))) * (0.5 + 0.5 * np.cos(ramp(hi, 2.0)))
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * w, x.shape[-1], axis=-1)


def _whiten(x, ridge=1e-2):
    """What is left of each channel after predicting it from its own last 50 ms."""
    n = x.shape[-1]
    r = np.stack([(x[..., k:] * x[..., : n - k]).sum(-1) / (n - k) for k in range(ORDER + 1)], -1)
    r = r / np.maximum(r[..., :1], 1e-6)
    lag = np.abs(np.subtract.outer(np.arange(ORDER), np.arange(ORDER)))
    a = np.linalg.solve(r[..., lag] + ridge * np.eye(ORDER), r[..., 1:, None])[..., 0]
    e = x.copy()
    for k in range(1, ORDER + 1):
        e[..., k:] -= a[..., k - 1, None] * x[..., : n - k]
    return e / np.sqrt(np.maximum((e**2).mean(-1, keepdims=True), 1e-6))


def inputs(windows, mask):
    """[n, 19, 2000] in microvolts -> the three views read by the network, [n, 19, 3, 2000]."""
    potential, laplacian = _operators(mask)
    x = _bandlimit(np.asarray(windows, float))
    v, lap = potential @ x, laplacian @ x
    soft = lambda q, c: c * np.tanh(q / c)
    views = [soft(v / SCALE, 15.0), soft(lap / SCALE, 15.0), soft(_whiten(v), 8.0)]
    return np.ascontiguousarray(np.stack(views, 2), np.float32)
