"""Union cohort: labelled folder + SME-study patients missing from it. Writes data/union.csv and any missing windows."""

import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO
from cohort import patient, digest, SEIZ, PSY
from prep import one
from sme_embed import recordings
from settings import EARLIER_STUDY as JNE

if __name__ == "__main__":
    lp = REPO / "data/private/link.json"
    link = json.load(open(lp))
    salt = (REPO / "data/private/salt").read_text()
    K = pd.read_csv(REPO / "data/cohort.csv", keep_default_na=False)
    K["key"] = [patient(c, Path(link[r]).stem) for c, r in zip(K.center, K.rec)]
    S = recordings()
    S["key"] = [patient(c, s) for c, s in zip(S.center, S.stem)]
    S["skey"] = [patient(c, s) for c, s in zip(S.center, S.subject)]
    edf = {}
    for root, c in (
        (JNE / "data/data_ihbas", "IHBAS"),
        (JNE / "data/data_max", "MAX"),
        (JNE / "data_max", "MAX"),
    ):
        for p in root.rglob("*"):
            if p.suffix.lower() == ".edf":
                edf.setdefault((c, p.parent.name, p.stem), p)
    have = {(c, k) for c, k in zip(K.center, K.key)}
    add, lost = [], 0
    for r in S.itertuples():
        if (r.center, r.key) in have or (r.center, r.skey) in have:
            continue
        p = edf.get((r.center, r.cls, r.stem))
        if p is None:
            lost += 1
            continue
        rid = "X" + hashlib.sha256(f"{salt}{r.center}{r.stem}{r.cls}".encode()).hexdigest()[:11]
        link[rid] = str(p)
        t = r.subtype if isinstance(r.subtype, str) else ""
        add.append(
            dict(
                rec=rid,
                pid=rid,
                center=r.center,
                y=int(r.label),
                family="other/unknown",
                age="",
                sex="",
                exclude="seizure wording" if not r.label and SEIZ.search(t) and not PSY.search(t) else "",
                key=r.key,
            )
        )
    print("to add", pd.DataFrame(add).groupby(["center", "y"]).size().to_dict(), "| no EDF found", lost)
    f = REPO / "data/windows_index.json"
    info = json.load(open(f))
    todo = [(a["rec"], link[a["rec"]]) for a in add if a["rec"] not in info]
    with ProcessPoolExecutor(6) as ex:
        info |= dict(ex.map(one, todo))
    json.dump(info, open(f, "w"))
    lp.write_text(json.dumps(link))
    lp.chmod(0o600)
    U = pd.concat([K, pd.DataFrame(add)], ignore_index=True)
    U = U[U.rec.map(lambda r: "n" in info.get(r, {})) & (U.center != "Medicade")].reset_index(drop=True)
    par = list(range(len(U)))

    def root(i):
        while par[i] != i:
            i = par[i]
        return i

    sg = {(r.center, k): r.group for r in S.itertuples() for k in (r.key, r.skey)}
    seen = {}
    U["group"] = [sg.get((c, k), "") for c, k in zip(U.center, U.key)]
    sig = {}
    for i, r in enumerate(U.itertuples()):
        w = np.load(REPO / f"data/windows/{r.rec}.npy", mmap_mode="r")
        tags = (
            [
                ("s", hashlib.md5(np.ascontiguousarray(w[j]).tobytes()).hexdigest())
                for j in (0, len(w) // 2, len(w) - 1)
            ]
            + [("k", r.center, r.key), ("p", r.pid)]
            + ([("g", r.group)] if r.group else [])
        )
        for t in tags:
            if t in seen and root(seen[t]) != root(i):
                if t[0] == "s":
                    sig[t] = 1
                par[root(i)] = root(seen[t])
            seen.setdefault(t, i)
    U["pid"] = [U.rec[root(i)] for i in range(len(U))]
    U["study"] = (U.group != "").groupby(U.pid).transform("max").astype(int)
    bad = U.groupby("pid").y.nunique()
    print("patients merged by identical signal", len(sig), "| opposite labels, dropped", int((bad > 1).sum()))
    U = U[~U.pid.isin(bad[bad > 1].index)]
    U = U[~U.exclude.isin(["both labels", "seizure wording", "not epilepsy"])]
    U.drop(columns=["key", "group"]).to_csv(REPO / "data/union.csv", index=False)
    q = U.drop_duplicates("pid")
    print(pd.crosstab([q.center, q.y], q.study).to_string(), len(q))
    b = [v["err"] for k, v in info.items() if k.startswith("X") and "err" in v]
    print("unreadable additions", len(b), b[:3])
