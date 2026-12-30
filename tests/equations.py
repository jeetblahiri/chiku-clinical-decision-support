"""The equations of the paper (Section 3 and Appendix C), written out in NumPy without the code of the tool.

``test_equations.py`` compares the two. They share the cleaned windows, the site positions and the weights.
"""

from math import factorial, pi, sqrt

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.special import erf, lpmv

FS, S, T, P, D, BLOCKS, HEADS = 200, 19, 2000, 40, 48, 3, 2


# ---- 1. three views of a window
def harmonics(q):
    """Real spherical harmonics of degrees 1 to 5 at unit vectors q, and the degree of each."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    phi, Y, deg = np.arctan2(q[:, 1], q[:, 0]), [], []
    for l in range(1, 6):
        for m in range(-l, l + 1):
            a = abs(m)
            n = sqrt((2 * l + 1) / (4 * pi) * factorial(l - a) / factorial(l + a))
            turn = 1 if m == 0 else sqrt(2) * (np.cos(m * phi) if m > 0 else np.sin(a * phi))
            Y.append(n * lpmv(a, l, q[:, 2]) * turn)
            deg.append(l)
    return np.stack(Y, 1), np.array(deg)


def views(x, sites, mask):
    Y, l = harmonics(sites)
    lam = 1 / (l * (l + 1))
    J = np.eye(S) - 1 / S
    lam = lam / np.mean(np.diag(J @ Y @ np.diag(lam) @ Y.T @ J))
    n = mask.sum()
    M = (np.eye(n) - 1 / n) @ Y[mask]
    f = np.fft.rfftfreq(T, 1 / FS)
    up, down = np.clip((f - 0.25) / 0.5, 0, 1), np.clip((f - 43) / 4, 0, 1)
    x = np.fft.irfft(np.fft.rfft(x) * (1 - np.cos(pi * up)) / 2 * (1 + np.cos(pi * down)) / 2, T)
    c = np.diag(lam) @ M.T @ np.linalg.solve(M @ np.diag(lam) @ M.T + 0.02 * np.eye(n), x[mask])
    v, lap = Y @ c, -Y @ np.diag(l * (l + 1) / 6) @ c
    u = np.zeros_like(v)
    for s in range(S):
        r = np.array([v[s, k:] @ v[s, : T - k] / (T - k) for k in range(11)])
        r = r / r[0]
        a = np.linalg.solve(r[abs(np.subtract.outer(range(10), range(10)))] + 0.01 * np.eye(10), r[1:])
        e = np.array(v[s])
        for k in range(1, 11):
            e[k:] -= a[k - 1] * v[s, :-k]
        u[s] = e / np.sqrt(np.mean(e**2))
    psi = lambda z, c: c * np.tanh(z / c)
    return np.stack([psi(v / 20, 15), psi(lap / 20, 15), psi(u, 8)], 1)  # [19, 3, 2000]


# ---- 2. the encoder
def encoder(W, z):
    g = lambda n: W[n].astype(float)
    norm = lambda h, n: (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5) * g(n + ".weight") + g(n + ".bias")
    line = lambda h, n: h @ g(n + ".weight").T + g(n + ".bias")
    p = np.arange(P)[:, None] / 10000 ** (2 * np.arange(D // 2) / D)
    tau = np.concatenate([np.sin(p), np.cos(p)], 1)
    tokens = z.reshape(S, 3, P, 50).transpose(0, 2, 1, 3).reshape(S, P, 150)
    H = line(tokens, "embed") + line(g("sig"), "site")[:, None] + tau

    def attention(h, n):  # over the last axis but one
        q, k, v = np.split(line(h, n + ".qkv"), 3, -1)
        d, out = D // HEADS, []
        for j in range(HEADS):
            c = slice(j * d, (j + 1) * d)
            a = q[..., c] @ k[..., c].swapaxes(-1, -2) / sqrt(d)
            a = np.exp(a - a.max(-1, keepdims=True))
            out.append(a / a.sum(-1, keepdims=True) @ v[..., c])
        return line(np.concatenate(out, -1), n + ".o")

    for b in range(BLOCKS):
        b = f"blocks.{b}."
        H = H + attention(norm(H, b + "nt"), b + "at")
        H = H + attention(norm(H, b + "ns").swapaxes(0, 1), b + "as_").swapaxes(0, 1)
        a = line(norm(H, b + "nm"), b + "m.fc1")
        H = H + line(a * (1 + erf(a / sqrt(2))) / 2, b + "m.fc2")
    H = norm(H, "norm")
    return np.concatenate([H.mean((0, 1)), H.max((0, 1)), H.mean(1).ravel(), H.max(1).ravel()])


# ---- 3. the two classical descriptions of one window
BAND = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30))
FRONT, BACK = range(7), range(12, 19)
PAIRS = [(0, 1), (2, 6), (3, 5), (7, 11), (8, 10), (12, 16), (13, 15), (17, 18)]


def classical(x):
    x = x - x.mean(0)
    f, p = welch(x, FS, nperseg=800)
    L = {b: np.log(p[:, (f >= i) & (f < j)].mean(1) + 1e-6) for b, (i, j) in BAND.items()}
    fit = ((f >= 2) & (f < 6)) | ((f > 14) & (f < 40) & (f != 25))
    out, extra = [], np.log(p + 1e-6)
    slope, level = np.polyfit(np.log(f[fit]), extra[:, fit].T, 1)
    extra = extra - level[:, None] - slope[:, None] * np.log(np.maximum(f, 1e-9))
    main = (f >= 6) & (f <= 13)
    q = np.maximum(extra[:, main], 0) + 1e-6
    w = p[:, (f >= 1) & (f < 30)]
    w = w / w.sum(1, keepdims=True)
    out += [slope, level, q.max(1), q @ f[main] / q.sum(1), L["alpha"] - L["theta"]]
    out += [extra[:, (f >= 4) & (f < 8)].mean(1), -(w * np.log(w + 1e-12)).sum(1)]
    lr = {b: np.array([L[b][i] - L[b][j] for i, j in PAIRS]) for b in BAND}
    out += [[L[b][BACK].mean() - L[b][FRONT].mean() for b in BAND], [abs(lr[b]).mean() for b in BAND]]
    out += [lr["theta"], lr["alpha"]]
    pairs = []
    for b in ("theta", "alpha"):
        a = hilbert(sosfiltfilt(butter(3, BAND[b], "band", fs=FS, output="sos"), x))[:, 100:-100:4]
        phase, env = np.angle(a), abs(a)
        K = np.array([[abs(np.sin(phase[i] - phase[j]).mean()) for j in range(S)] for i in range(S)])
        up = K[np.triu_indices(S, 1)]
        pairs += [up, K.mean(0), [up.mean()]]
        e = env - env.mean(1, keepdims=True)
        out += [[((e[:, k:] * e[:, :-k]).mean(1) / ((e**2).mean(1) + 1e-9)).mean() for k in (25, 50, 100)]]
        out += [np.log(env).std(1)]
    return np.concatenate(out), np.concatenate(pairs)


# ---- 4. scores, joining, result
def result(Q, x, e, h, mode):
    q = lambda k: Q[f"{mode}_{k}"]
    m, s, b = q("cen")[h], q("sd"), q("coef")
    z = [0.0 if np.isnan(v) else min(max((v - m[j]) / s[j], -4), 4) for j, v in enumerate(x)]
    z += [(v - q("ce")[h][k]) / q("se")[k] for k, v in enumerate(e)]
    a0, b0, c, d = q("cal")[h]
    total = q("int") + sum(i * j for i, j in zip(b, z))
    p = 1 / (1 + np.exp(-(a0 * total + b0)))
    return total, p, "unclear" if abs(total - c) < d else "epilepsy" if total > c else "away", z
