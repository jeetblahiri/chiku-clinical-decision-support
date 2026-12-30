"""Inner out-of-fold scores for SME and band power on the common folds. -> data/private/inner23.pkl"""

from engine2 import *

if __name__ == "__main__":
    import time

    t = time.time()
    d, _ = everyone()
    y, c = d.y.to_numpy(), d.center.to_numpy().astype(str)
    F = np.load(REPO / "data/private/seq/labels.npz")["fold"]
    FO = parts(d)
    assert all(set(FO[r][f][1]) == set(np.flatnonzero(F[r] == f)) for r in range(5) for f in range(5))
    R = {}
    with ProcessPoolExecutor(7) as ex:
        for k, r, f, s, q in ex.map(
            inner,
            [
                (k, r, f, tr, te, y, c)
                for k in (("raw", "SME"), ("raw", "band power"))
                for r in range(5)
                for f, (tr, te) in enumerate(FO[r])
            ],
        ):
            R[k[1], r, f] = s, q
    pickle.dump(R, open(REPO / "data/private/inner23.pkl", "wb"))
    print("done", len(R), round(time.time() - t), "s")
