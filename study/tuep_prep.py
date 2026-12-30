"""Temple epilepsy corpus, patient level, up to 4 recordings each, same windows as the hospitals (server). Source files are only read."""

import re, sys, json, collections
from pathlib import Path
from seq_prep import *
from settings import TUEP as B

if __name__ == "__main__":
    D = collections.defaultdict(list)
    for f in sorted(B.rglob("*.edf")):
        q = f.parts
        k = [i for i, p in enumerate(q) if p in ("00_epilepsy", "01_no_epilepsy")]
        if k and f.stat().st_size > 2_000_000:
            D[q[k[0] + 1], int(q[k[0]] == "00_epilepsy")].append(f)
    amb = {p for p, y in D if (p, 1 - y) in D}
    D = {k: v for k, v in D.items() if k[0] not in amb}
    P, pid, y = [], [], []
    for (p, l), F in sorted(D.items()):
        F = sorted({f.name: f for f in F}.values(), key=lambda f: f.name)
        S = collections.OrderedDict()
        for f in F:
            S.setdefault(
                re.sub(r"_t\d+$", "", f.stem),
                max(
                    [g for g in F if re.sub(r"_t\d+$", "", g.stem) == re.sub(r"_t\d+$", "", f.stem)],
                    key=lambda g: g.stat().st_size,
                ),
            )
        F = list(S.values())
        F = [F[i] for i in np.unique(np.linspace(0, len(F) - 1, min(4, len(F))).round().astype(int))]
        for f in F:
            P.append([str(f)])
            pid.append(p)
            y.append(l)
    print(
        "patients",
        {l: len({p for p, v in zip(pid, y) if v == l}) for l in (0, 1)},
        "recordings",
        len(P),
        "filed under both",
        len(amb),
        flush=True,
    )
    o = str(Path(__file__).parents[1] / "tuep.npy")
    n, K, T = run(P, o, 16)
    np.savez(o[:-4] + "_meta.npz", n=n, mask=K, start=T, pid=np.array(pid), y=np.array(y))
