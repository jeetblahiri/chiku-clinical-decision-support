"""Drug status at the time of the recording, and drug families -> data/drugs.csv (pseudonymous, coarse). Prints aggregates only."""

import datetime as D, json, re, sys, warnings
from collections import Counter
from pathlib import Path
import openpyxl, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO
from cohort import patient

warnings.filterwarnings("ignore")
from settings import WORKBOOKS as META

norm = lambda s: re.sub(r"\.0$|\W", "", str(s or "")).upper()
FAM = dict(
    valproate=r"VALP|EPILEX|ENCORATE|DICORATE|CHRONO|SOVAL|EPIVAL",
    levetiracetam=r"LEV[EIT]\w*(CETAM|CETM|SAM|RA|PIL|PSY)|LAVE\w*|EPILIV|KEPPRA|BRIV|BREVIPIL",
    sodium_channel=r"CARBAM|\bCBZ|OXC|OXETOL|ESLI|ZENOXA|ZEPTOL|TEGRET|EPTOIN|PH?N?E?N?YT|LAM[OI]|LAMET|LEMET|LACO",
    benzodiazepine=r"CLOBA|LOBAZ|FRI?ESIUM|CLONAZ|PETRIL|LONAZ|RIVOTRIL|CLOZAZ|ETILA|ZOLAM",
    barbiturate=r"PHENOBARB|GARD",
    topiramate=r"TOPI|TOPA",
    psychiatric=r"PEXEP|PAROX|FLUOX|MIRTAZ|AMITRIP|TRYPT|STALOPAM|ESCITAL|SERTR|RISPER|QUETIA",
)


def dates(v):
    if isinstance(v, D.datetime):
        o = [v.date()]
        if v.day <= 12:
            o.append(D.date(v.year, v.day, v.month))
        return o
    o = []
    for d, m, y in re.findall(r"(\d{1,2})\s*[/.\-]+\s*(\d{1,2})\s*[/.\-]+\s*(\d{2,4})", str(v or "")):
        try:
            o.append(D.date(int(y) + 2000 * (int(y) < 100), int(m), int(d)))
        except ValueError:
            pass
    return o


def header(p):
    v = dates(open(p, "rb").read(256)[168:176].decode("latin1"))
    return v[0] if v and 2015 <= v[0].year <= 2026 else None


none = lambda s: len(norm(s)) <= 3 or norm(s).startswith(("NO", "NIL", "NONE"))


def regular(s):
    return " ".join(
        x
        for x in re.split(r"[,;+\n]|TAB\b|\bAND\b", str(s or "").upper())
        if not re.search(r"SOS|PUFF|SPRAY|MEDISTAT|INSED|MIDACIP|NASAL", x)
    )


def status(K):
    """K: {(center, y, id): (pid, [files])} -> {pid: row}"""
    O, src = {}, Counter()
    for f, c, y, a, e in (
        ("Ihbas_Epilepsy.xlsx", "IHBAS", 1, 25, 34),
        ("Ihbas_Mimickers.xlsx", "IHBAS", 0, 23, 32),
        ("Max_Epilepsy.xlsx", "MAX", 1, 25, 34),
        ("Max_Mimickers.xlsx", "MAX", 0, 23, 32),
    ):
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
                len(r) <= a + 1
                or not norm(r[4])
                or (k := (c, y, norm(patient(c, str(r[4]).strip())))) not in K
            ):
                continue
            pid, files = K[k]
            if pid in O:
                continue
            H = [x for x in map(header, files) if x]
            S = dates(r[e])
            eeg = max(H) if H else S[0] if S else None
            src["header" if H else "sheet" if S else "none"] += 1
            st = dates(r[a - 2])
            start = min(st, key=lambda d: abs((d - eeg).days)) if st and eeg else None
            gap = (eeg - start).days if start else None
            nv, cur, prev = str(r[a - 3] or "").strip().upper()[:1], not none(r[a]), not none(r[a + 1])
            if nv == "Y" and not prev and (not cur or (gap is not None and gap <= 0)):
                s = "free"
            elif nv == "N" and (cur or prev) and not (gap is not None and gap < 0 and not prev):
                s = "exposed"
            else:
                s = "unclear"
            t = regular(r[a]) if cur else ""
            O[pid] = dict(
                pid=pid,
                center=c,
                y=y,
                status=s,
                naive=nv,
                gap=gap,
                agree=int(bool(S) and min(abs((x - z).days) for x in S for z in (H or S)) <= 7),
                **{n: int(bool(re.search(x, t))) for n, x in FAM.items()},
            )
    return O, src


if __name__ == "__main__":
    U = pd.read_csv(REPO / "data/union.csv", keep_default_na=False)
    link = json.load(open(REPO / "data/private/link.json"))
    K = {}
    for r in U.itertuples():
        K.setdefault((r.center, r.y, norm(patient(r.center, Path(link[r.rec]).stem))), (r.pid, []))[1].append(
            link[r.rec]
        )
    O, src = status(K)
    o = pd.DataFrame(O.values())
    q = U.drop_duplicates("pid")
    o = q[["pid", "center", "y", "age", "sex", "study"]].merge(
        o.drop(columns=["center", "y"]), on="pid", how="left"
    )
    o["status"] = o.status.fillna("unclear")
    o.to_csv(REPO / "data/drugs.csv", index=False)
    print("EEG date from", dict(src))
    print(o.groupby(["center", "y", "status"]).size().unstack(fill_value=0).to_string())
    x = o[o.status == "exposed"]
    print("exposed, share on each family")
    print(x.groupby(["center", "y"])[list(FAM)].mean().round(2).to_string())
    print("exposed with no family recognised", int((x[list(FAM)].sum(axis=1) == 0).sum()), "of", len(x))
    o["age"] = pd.to_numeric(o.age, errors="coerce")
    print(o.groupby(["center", "y", "status"]).age.agg(["median", "count"]).unstack().round(0).to_string())
