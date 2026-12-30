"""Windows, header fields, panel and Chiku features for the healthy controls; same code as the patients. python healthy_prep.py win | feat"""

import warnings

warnings.filterwarnings("ignore")
import sys, time, json, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from settings import RUNS

H = REPO / "data/private/healthy"


def win(a):
    """[pid, files] -> 90 ordered windows as for Chiku (seq_prep), 60 spread windows per file as for the panel (prep)"""
    from seq_prep import cut, NW
    import prep

    p, fs = a
    prep.OUT = H / "win"
    info = {f: prep.one((f[:-4], str(H / "raw" / f)))[1] for f in fs}
    try:
        r = cut([str(H / "raw" / f) for f in fs])
    except Exception as e:
        return p, info, None, None, 0
    if r is None:
        return p, info, None, None, 0
    W, k, _ = r
    n = len(W)
    j = np.arange(NW) % min(n, NW)
    return p, info, np.round(np.clip(W[j], -3200, 3200) * 10).astype(np.int16), k, n


def pan(a):
    import panel

    W = np.concatenate([np.load(H / f"win/{r}.npy") for r, _ in a])
    M = np.concatenate([np.tile(m, (len(np.load(H / f"win/{r}.npy", mmap_mode="r")), 1)) for r, m in a])
    j = np.linspace(0, len(W) - 1, min(60, len(W))).round().astype(int)
    panel.patient_windows = lambda _: (W[j].astype(np.float32), M[j])
    return panel.patient_panel(None)


if __name__ == "__main__":
    t = time.time()
    k = pd.read_pickle(H / "files.pkl")
    (H / "win").mkdir(exist_ok=True)
    if sys.argv[1] == "win":
        with ProcessPoolExecutor(6) as ex:
            R = list(ex.map(win, [(p, g.local.tolist()) for p, g in k.groupby("pid", sort=True)]))
        ok = [r for r in R if r[2] is not None and r[4] >= 6 and any("n" in v for v in r[1].values())]
        np.save(H / "hosp.npy", np.stack([r[2] for r in ok]))
        np.savez(
            H / "meta.npz",
            pid=np.array([r[0] for r in ok]),
            mask=np.stack([r[3] for r in ok]),
            n=np.array([r[4] for r in ok]),
        )
        json.dump({r[0]: r[1] for r in ok}, open(H / "info.json", "w"))
        print(
            "people",
            len(ok),
            "of",
            len(R),
            "clean windows",
            np.percentile([r[4] for r in ok], (0, 25, 50, 75, 100)),
        )
    else:
        I = json.load(open(H / "info.json"))
        z = np.load(H / "meta.npz")
        with ProcessPoolExecutor(6) as ex:
            E = list(
                ex.map(pan, [[(f[:-4], v["mask"]) for f, v in I[p].items() if "n" in v] for p in z["pid"]])
            )
        import torch
        from chiku.models import build

        D = torch.device("mps")
        O = {}
        for n, run in (("S0", "s5_chiku_s_muon_w800k_r0"), ("T0", "s4_distill_t2_w400k_r0")):
            q = torch.load(RUNS / f"{run}/embed.pt", map_location="cpu", weights_only=False)
            m = build(q["arch"], q["size"], **q["kw"])
            m.load_state_dict(q["state"], strict=True)
            m = m.float().to(D).eval()
            X = np.load(H / "hosp.npy", mmap_mode="r")
            o = []
            with torch.no_grad():
                for x, kk in zip(X, z["mask"]):
                    h = m.enc(
                        m.front(
                            torch.from_numpy(x.astype(np.float32) / 10).to(D),
                            torch.from_numpy(np.tile(kk, (90, 1))).to(D),
                        )[0]
                    ).float()
                    o.append(
                        torch.cat(
                            [h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)], -1
                        )
                        .mean(0)
                        .cpu()
                        .numpy()
                    )
            O[n] = np.stack(o)
        np.savez(
            H / "feat.npz",
            pid=z["pid"],
            S0=O["S0"],
            T0=O["T0"],
            panel=np.nan_to_num(np.stack([e[0] for e in E])),
            lag=np.nan_to_num(np.stack([e[1] for e in E])),
        )
        print({a: v.shape for a, v in O.items()})
    print(round(time.time() - t), "s")
