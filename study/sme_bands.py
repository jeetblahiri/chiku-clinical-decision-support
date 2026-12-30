"""Band covariances (SME study code) on the same picked epochs, so both models see identical signal."""

import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sme_embed import SME, OUT, picks, recordings

sys.path.insert(0, str(SME))
from sme_epimim import spectral as S


def one(p):
    a = np.load(p, mmap_mode="r")
    j = picks(len(a))
    b = S.band_covariances(np.asarray(a[j]))
    return j, np.stack([S._vech(b[k]) for k in S.BAND_NAMES], 1).astype(np.float32)


if __name__ == "__main__":
    d = recordings()
    with ProcessPoolExecutor(5) as ex:
        R = list(ex.map(one, d.path))
    np.savez(
        OUT / "bandcov.npz",
        V=np.concatenate([r[1] for r in R]),
        rec=np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(R)]),
        pos=np.concatenate([r[0] for r in R]),
    )
    print("ok", sum(len(r[0]) for r in R))
