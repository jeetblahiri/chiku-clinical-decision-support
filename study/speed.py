"""Size, time and memory of the tool on this Mac. python speed.py -> results/speed.txt"""

import sys, time, os, json, resource, warnings

warnings.filterwarnings("ignore")
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np, torch
from chiku_support import decision as model, encoder, signals

torch.set_num_threads(1)
mem = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print("start-up memory MB", round(mem()))


def load(n):
    return encoder.load(n), (encoder.WEIGHTS / encoder.CHECKPOINTS[n]).stat().st_size / 1e6


x = torch.randn(1, 19, 2000) * 20
k = torch.ones(1, 19)
for n, t in (("2.5M", "2.5M"), ("122K", "122K")):
    m, mb = load(n)
    T = []
    with torch.no_grad():
        for i in range(60):
            a = time.perf_counter()
            h = m.enc(m.front(x, k.bool())[0])
            T.append(time.perf_counter() - a)
    print(
        t,
        "encoder parameters",
        sum(p.numel() for p in m.enc.parameters()),
        "all",
        sum(p.numel() for p in m.parameters()),
        "file MB",
        round(mb, 2),
        "| one 10-s window, one core, ms",
        round(1e3 * np.median(T[10:]), 1),
    )
print("decision model file KB", round((REPO / "weights/decision_model.npz").stat().st_size / 1e3))
L = json.load(open(REPO / "data/private/link.json"))
fs = [p for r, p in list(L.items())[::37]][:24]
A, B, C, U = [], [], [], []
P = dict(np.load(REPO / "weights/decision_model.npz"))
encoder.embed(np.zeros((1, 19, 2000)), np.ones(19, bool))
for p in fs:
    try:
        a = time.perf_counter()
        W, mk, tt, tot = signals.windows(p)
        b = time.perf_counter()
        f1 = encoder.embed(W[:1], mk)[0]
        d = time.perf_counter()
        F, bg, info = signals.features(p)
        e = time.perf_counter()
        model.predict(P, [5, 30, 1, 0, 0, 0, 0, 0], F, "1", "full")
        g = time.perf_counter()
        A.append(b - a)
        B.append(d - b)
        C.append(e - d)
        U.append(g - e)
    except signals.Problem:
        pass
q = lambda v: f"{np.median(v):.3f} (longest {max(v):.3f})"
print(
    "files",
    len(A),
    "| read and clean s",
    q(A),
    "| Chiku on 10 s",
    q(B),
    "| whole recording, file to features s, one core",
    q(C),
    "| decision s",
    f"{np.median(U):.5f}",
)
print("peak memory MB", round(mem()))
