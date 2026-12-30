"""Held-out readout weights of the frozen 2.5M Chiku, and ten windows per patient for the GPU. No names or IDs leave this Mac."""

import sys, lzma, numpy as np
from concurrent.futures import ProcessPoolExecutor
from site_eval import *
from ridge_ import ridge

O = REPO / "data/private/perturb"


def w(a):
    r, f = a
    X = np.load(REPO / "data/site/feat_S0_hosp.npz")["X"].astype(float)
    i = np.flatnonzero(FO[r] != f)
    mu, sd, v, q = ridge(X[i], y[i], c[i], r)
    v = v / sd
    b = q - mu @ v
    s = (X[i] @ v + b).std()
    return r, f, v / s, b / s


def pack(k):
    x = np.asarray(np.load(S / "hosp.npy", mmap_mode="r")[k::12, 4::9])
    d = np.diff(x, axis=-1, prepend=0).astype("<i2")
    (O / f"w{k}.xz").write_bytes(
        lzma.compress(np.frombuffer(d.tobytes(), np.uint8).reshape(-1, 2).T.tobytes(), preset=1)
    )
    return x.shape


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as ex:
        A = ex.map(w, [(r, f) for r in range(5) for f in range(5)])
        print(list(ex.map(pack, range(12)))[0])
        W, B = np.zeros((5, 5, 6400)), np.zeros((5, 5))
        for r, f, v, b in A:
            W[r, f], B[r, f] = v, b
    np.savez(
        O / "weights.npz", W=W.astype(np.float32), B=B, fold=FO, mask=np.load(S / "hosp_meta.npz")["mask"]
    )
