"""First 90 clean 10-s windows per patient in time order, 200 Hz int16 at 0.1 uV, + channel mask. python seq_prep.py"""

from settings import SERVER
import hashlib, json, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np

warnings.filterwarnings("ignore")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from edf import WIN, condition, segments

NW, SKIP = 90, 60


def cut(paths, span=1800):
    """-> windows [n,19,2000] in uV, mask, window start seconds"""
    O, T, K, base = [], [], None, 0.0
    for p in paths:
        segs, mask = segments(p, SKIP + span)
        if mask is None:
            continue
        t = 0.0
        for x, fs in segs:
            y = np.clip(condition(x, fs), -3000, 3000)
            s = max(0, int((SKIP - t) * 200)) if t < SKIP else 0
            n = max(0, (y.shape[1] - s) // WIN)
            if n:
                w = y[:, s : s + n * WIN].reshape(19, n, WIN).transpose(1, 0, 2)
                r = np.sqrt((w**2).mean(-1))[:, mask]
                g = ((r > 0.5) & (r < 250)).all(1)
                O.append(w[g].astype(np.float32))
                T.append((base + t + s / 200 + 10 * np.arange(n))[g])
            t += x.shape[1] / fs
        base += t
        K = mask if K is None else K & mask
    if not O or not sum(map(len, O)):
        return None
    return np.concatenate(O), K, np.concatenate(T)


def one(a):
    i, paths, out = a
    try:
        r = cut(paths)
        if r is None:
            return i, 0, None, None
        W, K, T = r
        n = len(W)
        j = np.arange(NW) % min(n, NW)
        M = np.lib.format.open_memmap(out, "r+")
        M[i] = np.round(np.clip(W[j], -3200, 3200) * 10).astype(np.int16)
        M.flush()
        return i, n, K, T[j]
    except Exception as e:
        return i, 0, None, f"{type(e).__name__}: {e}"


def run(P, out, workers):
    np.lib.format.open_memmap(out, "w+", np.int16, (len(P), NW, 19, 2000)).flush()
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(one, [(i, p, out) for i, p in enumerate(P)], chunksize=4))
    n = np.array([r[1] for r in R])
    K = np.stack([r[2] if r[2] is not None else np.zeros(19, bool) for r in R])
    T = np.stack([r[3] if isinstance(r[3], np.ndarray) else np.full(NW, np.nan) for r in R])
    print(
        "done",
        len(P),
        "failed",
        int((n == 0).sum()),
        "under 90:",
        int(((n > 0) & (n < NW)).sum()),
        [r[3] for r in R if isinstance(r[3], str)][:3],
        flush=True,
    )
    return n, K, T


if __name__ == "__main__":
    from window_embed import roster, REPO

    R = REPO / "data/private"
    link = json.load(open(R / "link.json"))
    salt = (R / "salt").read_text()
    t = time.time()
    for o in json.load(open(R / "server_matches.json")):
        link["L" + hashlib.sha256(f"{salt}{o['c']}{o['id']}{o['y']}".encode()).hexdigest()[:11]] = str(
            R / "locked_test_2/raw" / o["path"][len(SERVER) :]
        )
    pt = roster()
    P = [[link[r] for r in q] for q in pt.recs]
    print("files present", all(os.path.exists(f) for q in P for f in q))
    n, K, T = run(P, str(R / "seq/hosp.npy"), 8)
    np.savez(R / "seq/hosp_meta.npz", n=n, mask=K, start=T)
    print(round(time.time() - t), "s")
