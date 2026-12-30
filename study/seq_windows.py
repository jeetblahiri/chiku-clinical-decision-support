"""Frozen window scores, outer and inner out-of-fold (server,. python seq_windows.py ENC -> ws_{enc}.npz
outer [5,5,n,90]: every patient scored by the outer model of partition r, fold f; inner [5,5,n,90]: training patients scored by models that excluded them
"""

from seq_core import *
from ridge_ import ridge
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import StratifiedKFold

L = np.load(Z / "labels.npz")
y, c, FO = L["y"], L["c"].astype(str), L["fold"]
n = sys.argv[1]
X = np.load(Z / f"feat_{n}_hosp.npz")["X"].astype(np.float64)


def job(a):
    r, f, g = a
    tr = np.flatnonzero(FO[r] != f)
    if g < 0:
        i, o = tr, np.arange(len(y))
    else:
        q = list(
            StratifiedKFold(4, shuffle=True, random_state=100 + r).split(
                tr, np.char.add(c[tr], y[tr].astype(str))
            )
        )[g]
        i, o = tr[q[0]], tr[q[1]]
    mu, sd, w, b = ridge(X[i], y[i], c[i], r)
    v = w / sd
    s = X[i] @ v
    return r, f, g, o, v / s.std(), -s.mean() / s.std()


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        J = list(ex.map(job, [(r, f, g) for r in range(5) for f in range(5) for g in range(-1, 4)]))
    print(n, "classifiers", round(time.time() - t), "s", flush=True)
    d = Data("hosp")
    m = load(n)
    V = torch.tensor(np.stack([j[4] for j in J], 1), dtype=torch.float, device=DEV)
    b = torch.tensor([j[5] for j in J], dtype=torch.float, device=DEV)
    S = np.zeros((len(y), 90, len(J)), np.float32)
    with torch.no_grad():
        for i in range(len(y)):
            x, k = d.get(i, slice(None))
            S[i] = (pool(m.enc(m.front(x, k)[0]).float()) @ V + b).cpu().numpy()
    O, I = np.zeros((5, 5, len(y), 90), np.float32), np.full((5, 5, len(y), 90), np.nan, np.float32)
    for q, (r, f, g, o, *_) in enumerate(J):
        if g < 0:
            O[r, f] = S[:, :, q]
        else:
            I[r, f, o] = S[o, :, q]
    np.savez(Z / f"ws_{n}.npz", outer=O.astype(np.float16), inner=I.astype(np.float16))
    print(n, "windows", round(time.time() - t), "s", flush=True)
