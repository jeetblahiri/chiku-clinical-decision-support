"""Windows of unlabelled people only. python site_prep.py  -> arc_{0,1}.npy, arc_{0,1}_meta.npz"""

import collections
from seq_prep import *

Z = Path(__file__).resolve().parents[1]
CAP = {"0": 40, "1": 95}
TOT = 80000


def ppl(a):
    k, ps, cap = a
    O, K = [], []
    per = max(8, -(-cap // len(ps)))
    for p in ps:
        try:
            r = cut([p], 2400)
        except Exception:
            continue
        if r is None or len(r[0]) < 4:
            continue
        W, m, _ = r
        j = np.unique(np.linspace(0, len(W) - 1, min(per, len(W))).round().astype(int))
        O.append(np.round(np.clip(W[j], -3200, 3200) * 10).astype(np.int16))
        K += [m] * len(j)
    return (k, np.concatenate(O)[:cap], np.stack(K)[:cap]) if O else (k, None, None)


if __name__ == "__main__":
    R = json.load(open(Z / "archive.json"))
    for s in ("0", "1"):
        t = time.time()
        G = collections.defaultdict(list)
        [G[h].append(p) for p, _, h in R[s]]
        rng = np.random.default_rng(0)
        ks = sorted(G)
        rng.shuffle(ks)
        M = np.lib.format.open_memmap(Z / f"arc_{s}.npy", "w+", np.int16, (TOT, 19, 2000))
        n = 0
        K, P = np.zeros((TOT, 19), bool), np.zeros(TOT, int)
        with ProcessPoolExecutor(18) as ex:
            for i, (k, w, m) in enumerate(ex.map(ppl, [(k, G[k][:4], CAP[s]) for k in ks], chunksize=2)):
                if w is None or n >= TOT:
                    continue
                e = min(TOT, n + len(w))
                M[n:e] = w[: e - n]
                K[n:e] = m[: e - n]
                P[n:e] = i
                n = e
        M.flush()
        np.savez(Z / f"arc_{s}_meta.npz", n=n, mask=K[:n], person=P[:n])
        print(s, "windows", n, "people", len(set(P[:n])), round(time.time() - t), "s", flush=True)
