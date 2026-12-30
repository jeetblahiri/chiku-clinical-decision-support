"""Chiku's output for every window: data/win_{encoder}.npy [patients, 60, 1920] and counts. python window_embed.py ENCODER"""

import sys, json, time
from finetune2 import *


def roster():
    """all usable patients in the pooled order: pid center y status recs"""
    d = pd.read_csv(REPO / "data/drugs.csv", keep_default_na=False)[["pid", "center", "y", "status"]]
    t = pd.read_csv(REPO / "data/lock2.csv", keep_default_na=False)
    t = t[t.usable == 1][["pid", "center", "y", "status"]]
    windows.idx |= json.load(open(REPO / "data/lock2_index.json"))
    r = cohort2("union").set_index("pid").recs
    d["recs"] = [r[p] for p in d.pid]
    t["recs"] = [[p] for p in t.pid]
    return pd.concat([d, t], ignore_index=True)


def patient_windows(recs, n=60):
    W = np.concatenate([np.load(REPO / f"data/windows/{r}.npy") for r in recs])
    K = np.concatenate([np.tile(windows.idx[r]["mask"], (windows.idx[r]["n"], 1)) for r in recs])
    j = np.linspace(0, len(W) - 1, min(n, len(W))).round().astype(int)
    return W[j].astype(np.float32), K[j]


if __name__ == "__main__":
    name = sys.argv[1]
    pt = roster()
    m = load(name).to(DEV)
    t = time.time()
    Z = np.lib.format.open_memmap(REPO / f"data/win_{name}.npy", "w+", np.float32, (len(pt), 60, 1920))
    N = np.zeros(len(pt), int)
    BPW = np.zeros((len(pt), 60, 5, 19), np.float32)
    with torch.no_grad():
        for i, r in enumerate(pt.recs):
            x, k = patient_windows(r)
            h = (
                pool(m.enc(m.front(torch.from_numpy(x).to(DEV), torch.from_numpy(k).to(DEV))[0]))
                .float()
                .cpu()
                .numpy()
            )
            Z[i, : len(h)] = h
            N[i] = len(h)
            if name == "tuh_distill_r0":
                f = np.fft.rfftfreq(2000, 1 / 200)
                P = np.abs(np.fft.rfft(x * np.hanning(2000), axis=-1)) ** 2
                BPW[i, : len(x)] = np.stack(
                    [
                        np.log(P[..., (f >= a) & (f < b)].mean(-1) + 1e-3)
                        for a, b in ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
                    ],
                    1,
                )
    Z.flush()
    np.save(REPO / "data/win_count.npy", N)
    if name == "tuh_distill_r0":
        np.save(REPO / "data/win_bands.npy", BPW)
    print(name, Z.shape, "windows", int(N.sum()), round(time.time() - t), "s", flush=True)
