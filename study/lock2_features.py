"""Second locked set: windows and frozen features by the same code as the development patients. Prints no diagnosis-related number.
python lock2_features.py prep | ENCODER | raw"""

from settings import SERVER
import hashlib, json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO

R = REPO / "data/private"
IDX = REPO / "data/lock2_index.json"


def table():
    return pd.read_csv(REPO / "data/lock2.csv", keep_default_na=False)


def main():
    warnings.filterwarnings("ignore")
    a = sys.argv[1]
    if a == "prep":
        from prep import one
        from drugs import status, norm

        salt = (R / "salt").read_text()
        M = json.load(open(R / "server_matches.json"))
        K, todo = {}, []
        for o in M:
            rid = "L" + hashlib.sha256(f"{salt}{o['c']}{o['id']}{o['y']}".encode()).hexdigest()[:11]
            f = str(R / "locked_test_2/raw" / o["path"][len(SERVER) :])
            K[o["c"], o["y"], o["id"]] = (rid, [f])
            todo.append((rid, f))
        with ProcessPoolExecutor(7) as ex:
            info = dict(ex.map(one, todo, chunksize=4))
        json.dump(info, open(IDX, "w"))
        O, src = status(K)
        assert len(O) == len(K) == 265
        t = pd.DataFrame(O.values())
        t["usable"] = t.pid.map(lambda p: int("n" in info[p]))
        t[["pid", "center", "y", "status", "gap", "usable"]].to_csv(REPO / "data/lock2.csv", index=False)
        print("prepared", len(t), "usable", int(t.usable.sum()), dict(src))
        return
    import finetune2 as f2

    f2.windows.idx |= json.load(open(IDX))
    t = table()
    t = t[t.usable == 1]
    if a == "raw":
        import compare2 as c2

        with ProcessPoolExecutor(6) as ex:
            E = list(ex.map(c2.one, [("union", [p]) for p in t.pid], chunksize=4))
            s = np.nan_to_num(
                np.stack(
                    list(ex.map(c2.AG._agg_one, [e[0] for e in E], ["trajectory"] * len(E), chunksize=4))
                )
            )
        np.savez(
            REPO / "data/lock2_raw.npz",
            pid=t.pid.to_numpy().astype(str),
            sme=s,
            power=np.stack([e[1].mean(0) for e in E]),
        )
    else:
        import torch
        from background import stats

        m = f2.load(a).to(f2.DEV)
        O = {}
        with torch.no_grad():
            for p in t.pid:
                W = np.load(REPO / f"data/windows/{p}.npy")
                k = np.tile(f2.windows.idx[p]["mask"], (len(W), 1))
                j = np.linspace(0, len(W) - 1, min(60, len(W))).round().astype(int)
                h, L = m.enc(
                    m.front(
                        torch.from_numpy(W[j].astype(np.float32)).to(f2.DEV),
                        torch.from_numpy(k[j]).to(f2.DEV),
                    )[0],
                    layers=True,
                )
                for n, x in stats(h).items():
                    O.setdefault(f"{n}3", []).append(x)
        np.savez(
            REPO / f"data/lock2_{a}.npz",
            pid=t.pid.to_numpy().astype(str),
            **{k: np.nan_to_num(np.stack(v)) for k, v in O.items()},
        )
    print(a, len(t), "done", flush=True)


if __name__ == "__main__":
    main()
