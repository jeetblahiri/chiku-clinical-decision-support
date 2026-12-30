"""Episode descriptions in patient order, diagnostic words removed; kept in memory, never printed"""

import hashlib
from questions import *


def texts():
    from pooled import everyone

    U = pd.read_csv(REPO / "data/union.csv", keep_default_na=False)
    link = json.load(open(REPO / "data/private/link.json"))
    R = REPO / "data/private"
    salt = (R / "salt").read_text()
    Kk = {}
    for r in U.itertuples():
        Kk.setdefault((r.center, r.y, norm(patient(r.center, Path(link[r.rec]).stem))), r.pid)
    for o in json.load(open(R / "server_matches.json")):
        Kk[o["c"], o["y"], o["id"]] = (
            "L" + hashlib.sha256(f"{salt}{o['c']}{o['id']}{o['y']}".encode()).hexdigest()[:11]
        )
    O = {}
    for (c, y), (f, C) in COL.items():
        B = [
            list(r)
            for r in openpyxl.load_workbook(META / f, read_only=True, data_only=True)
            .worksheets[0]
            .iter_rows(values_only=True)
        ]
        h = next(
            i for i, r in enumerate(B) if any(str(x).strip().upper() in ("IHBAS ID", "MAX ID") for x in r)
        )
        for r in B[h + 1 :]:
            if (
                len(r) <= 45
                and len(r) <= C["ied"]
                or not norm(r[4])
                or (k := (c, y, norm(patient(c, str(r[4]).strip())))) not in Kk
                or Kk[k] in O
            ):
                continue
            p = up(r[C["pres"]])
            O[Kk[k]] = (
                "" if NM(p) else re.sub(r"\s+", " ", re.sub(r"[^A-Z ]", " ", re.sub(FORBID, " ", p))).strip()
            )
    d, _ = everyone()
    return np.array([O.get(p, "") for p in d.pid], dtype=object)
