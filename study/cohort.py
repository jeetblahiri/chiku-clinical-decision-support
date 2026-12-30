"""Cohort table from the labelled folders. Hospital identifiers stay in data/private."""

import csv, hashlib, json, os, re, secrets
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import openpyxl

REPO = Path(__file__).resolve().parents[1]
from settings import RECORDINGS as SRC, SAME_PATIENT as MERGE, WORKBOOKS as META

DIRS = {"IHBAS": "labeled_ihbas", "MAX": "labeled_max", "Medicade": "data_medicade"}

SEIZ = re.compile(r"(?<![A-Z])(SD|CPS|GTCS)(?![A-Z])|SEIZURE|SEIU|EPILEP", re.I)
PSY = re.compile(r"PSYCHOGENIC|PSUEDO|PSEUDO", re.I)
FAM = [
    ("psychogenic", r"PNE|PSYCHOGENIC|PSUEDO|PSEUDO|DISSOC|CONVERSION|FUNCTIONAL|PANIC|GAD|ANXIETY"),
    ("syncope/cardiac", r"SYNCO|CARDI|VASOVAGAL|TACKY|MOBITZ|CAD"),
    ("cerebrovascular", r"TIA|STROKE|VERTIGO"),
]


def patient(center, stem):
    if center == "IHBAS":
        return stem
    m = re.match(r"([A-Za-z]*)\s*(\d+)", stem)
    k = m.group(1).upper() + m.group(2) if m else stem
    return MERGE.get(k, k)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def ages():
    out = {}
    for f in sorted(META.glob("*.xlsx")):
        for ws in openpyxl.load_workbook(f, read_only=True, data_only=True).worksheets:
            col = None
            for r in ws.iter_rows(values_only=True):
                t = [re.sub(r"\s+", " ", str(c)).strip().lower() if c is not None else "" for c in r]
                if col is None:
                    a = next((i for i, c in enumerate(t) if c.startswith("age") and "year" in c), None)
                    g = next((i for i, c in enumerate(t) if c == "gender"), None)
                    k = next((i for i, c in enumerate(t) if c in ("ihbas id", "max id")), None)
                    if None not in (a, g, k):
                        col = (a, g, k)
                    continue
                a, g, k = (r[i] if i < len(r) else None for i in col)
                k = re.sub(r"\.0$|\W", "", str(k or "")).upper()
                m = re.search(r"\d+(\.\d+)?", str(a or ""))
                s = str(g or "").strip().upper()[:1]
                if k and m and 0 < float(m.group()) < 100:
                    out.setdefault(
                        ("IHBAS" if "ihbas" in f.name.lower() else "MAX", k),
                        (float(m.group()), s if s in "MF" else ""),
                    )
    return out


def main():
    files = [
        (c, cl, p)
        for c, d in DIRS.items()
        for cl in ("Epileptic", "Mimickers")
        for p in sorted((SRC / d / cl).iterdir())
        if p.suffix.lower() == ".edf"
    ]
    sizes = Counter(p.stat().st_size for *_, p in files)
    need = [p for *_, p in files if sizes[p.stat().st_size] > 1]
    with ProcessPoolExecutor(6) as ex:
        dg = dict(zip(need, ex.map(digest, need)))
    sub = {
        (r["Center"], r["Class"], r["Subject_ID"]): r["Subtype"].strip()
        for r in csv.DictReader(open(SRC / "edf_subject_metadata_final.csv"))
    }
    key = REPO / "data/private/salt"
    if not key.exists():
        key.write_text(secrets.token_hex(16))
        os.chmod(key, 0o600)
    salt, age = key.read_text(), ages()
    cls_by_dig, cls_by_pat = defaultdict(set), defaultdict(set)
    for c, cl, p in files:
        cls_by_dig[dg.get(p, str(p))].add(cl)
        cls_by_pat[c, patient(c, p.stem)].add(cl)
    rows, link, seen = [], {}, set()
    for c, cl, p in files:
        k, d = patient(c, p.stem), dg.get(p, str(p))
        t = sub.get((c, cl, p.stem), "")
        why = ""
        if len(cls_by_dig[d]) > 1 or len(cls_by_pat[c, k]) > 1:
            why = "both labels"
        elif d in seen:
            why = "duplicate"
        elif cl == "Mimickers" and SEIZ.search(t) and not PSY.search(t):
            why = "seizure wording"
        elif cl == "Epileptic" and t == "SSPE":
            why = "not epilepsy"
        seen.add(d)
        rid = c[:2].upper() + hashlib.sha256(f"{salt}{c}{p.name}{cl}".encode()).hexdigest()[:10]
        pid = c[:2].upper() + hashlib.sha256(f"{salt}{c}{k}".encode()).hexdigest()[:10]
        if cl == "Epileptic":
            fam = (
                "focal"
                if re.search(r"focal|focl|SLEEP", t, re.I) and "Combined" not in t
                else "generalised" if "Generalized Epilepsy" in t else "other/unknown"
            )
        else:
            fam = next((n for n, x in FAM if re.search(x, t, re.I)), "other/unknown")
        a, s = age.get((c, re.sub(r"\W", "", p.stem).upper()), ("", ""))
        rows.append(
            dict(rec=rid, pid=pid, center=c, y=int(cl == "Epileptic"), family=fam, age=a, sex=s, exclude=why)
        )
        link[rid] = str(p)
    with open(REPO / "data/cohort.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    lp = REPO / "data/private/link.json"
    lp.write_text(json.dumps(link))
    os.chmod(lp, 0o600)
    for c in DIRS:
        for y in (1, 0):
            R = [r for r in rows if r["center"] == c and r["y"] == y]
            K = [r for r in R if not r["exclude"]]
            A = sorted(r["age"] for r in K if r["age"] != "")
            print(
                c,
                "epi" if y else "mim",
                "files",
                len(R),
                "kept",
                len(K),
                "patients",
                len({r["pid"] for r in K}),
                "excluded",
                dict(Counter(r["exclude"] for r in R if r["exclude"])),
                "age n/median",
                len(A),
                A[len(A) // 2] if A else None,
                "sex",
                dict(Counter(r["sex"] for r in K)),
                dict(Counter(r["family"] for r in K)),
            )


if __name__ == "__main__":
    main()
