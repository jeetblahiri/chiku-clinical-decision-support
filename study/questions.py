"""Patient-answerable questions from the clinical workbooks, one row per patient of the 1,061 -> data/private/questions.pkl. Prints aggregates only."""

from settings import SERVER
import warnings

warnings.filterwarnings("ignore")
import pickle, openpyxl
from drugs import *

COL = {
    ("IHBAS", 1): (
        "Ihbas_Epilepsy.xlsx",
        dict(
            age=7,
            sex=8,
            dx=11,
            type=12,
            dur=17,
            freq=18,
            last=19,
            lastdur=20,
            pres=21,
            com=28,
            find=31,
            eeg=34,
            ied=44,
        ),
    ),
    ("IHBAS", 0): (
        "Ihbas_Mimickers.xlsx",
        dict(
            age=7,
            sex=8,
            dx=11,
            type=12,
            dur=15,
            freq=16,
            last=17,
            lastdur=18,
            pres=19,
            com=26,
            find=29,
            eeg=32,
            ied=42,
        ),
    ),
    ("MAX", 1): (
        "Max_Epilepsy.xlsx",
        dict(
            age=7,
            sex=8,
            dx=11,
            type=12,
            dur=17,
            freq=18,
            last=19,
            lastdur=20,
            pres=21,
            com=28,
            find=31,
            eeg=34,
            ied=45,
        ),
    ),
    ("MAX", 0): (
        "Max_Mimickers.xlsx",
        dict(
            age=7,
            sex=8,
            dx=10,
            type=12,
            dur=15,
            freq=16,
            last=17,
            lastdur=18,
            pres=19,
            com=26,
            find=29,
            eeg=32,
            ied=43,
        ),
    ),
}
SYM = {
    "loses consciousness": r"\bLOC\b|UNCON|UNAWAR|UNRESP|CON\w*IOUS\w*|AWARNESS|AWARENESS|SENSELESS",
    "bites tongue": r"(TON\w*|TOU\w*|TOG\w*|\bT)\W*(BIT|IS BIT)|TONGUEBITE",
    "froths at the mouth": r"FRO\w*TH|FROTH|SALAIVA|FRONTING",
    "clenches teeth": r"TEETH|TEATH|TAATH|\bTEET\b|CLENCH|CLINCH|CLECH|ELENCH|CLIMCH|CLEANCH|\bJAW",
    "body goes stiff": r"STIF|STEF|STURRING|POSTUR|DYSTON|TIGHTENING",
    "jerks or shakes": r"JER?K|JEEK|TWIT?CH|SHAK|MY?O?CLON|VIBRAT|TREM",
    "eyes roll up": r"ROLLING|UREB|UROEB|UPERLL|UPWARD",
    "loses urine": r"INCON|INCOT|CONTINENCE|URINARY|URINE|URINAY|WETTING|\bUIC\b",
    "turns to one side": r"AVER|AVES|AWER|VERSI|VERRI|DEVI",
    "one side of the body": r"\b(LT|RT|LEFT|RIGHT)\b|ONE SIDE",
    "happens in sleep": r"SLEEP(?!INESS)|NIGHT|NOCTUR",
    "warning feeling before": r"\bAUR?A|\bAUTA|AURAS|EPIG",
    "confused or drowsy after": r"\bPIC\b|POST ?ICT|POSTICAL|CONFU|CANFU|CONFF|CONFV|DROWS|DROWN|SLEEPINESS",
    "falls": r"\bFALL|\bFELL|DROPPING|COLLAPS",
    "stares or stops": r"STARE|ARREST|VACANT|BLANK\b|BLINK|ABSENCE|LOOK",
    "faints or blacks out": r"FAINT|BLACK ?OUT|BLANK ?OUT|LIGHT ?HEAD",
    "dizzy": r"DIZ|GIDD|VERTIG|SPIN+ING",
    "mood or behaviour": r"NERVOUS|ANXI|ANGER|MOOD|CRYING|TEARFUL|WEEP|AGIT|AGG|BE?R?HAV|DEP\w*RES|STRESS|PANIC|EMOTION|FEARF|GHABR|VIOLEN|SHOUT|ABUS|SUFFOC",
    "breath, heart or sweating": r"BR?EA?TH|PALPIT|CHEST|SWEAT|PERSPIR|\bCOLD|HYPERVENT|SHIV|HEART|CHILL|\bBP\b",
    "pain, numbness or weakness": r"NUMB|NUMN|TINGL|WEAK|WEEK?NESS|PARA?ESTH|\bPAIN|BURNING|ACHE\b(?<!HEADACHE)|HEAV",
    "speech trouble": r"SPEECH|SPEAK|SLUR|TALK",
    "vision trouble": r"VISI|VESION|VISUAL|BLU?R",
}
COMQ = {
    "headaches": r"HEAD?A?.?ACH|HEDACHE|HEADAHE|MIGRAIN|CEPHAL|HEMICRAN",
    "blood pressure, sugar or heart": r"HYPERTENS|\bHT\w*|\bDM\b|DIAB|DIBET|\bCAD\b|\bCKD|SUGAR|AICD|HOCM|\bAV\b",
    "head injury or brain illness": r"HEAD INJ|INJURY|TRAUMA|MENING|ENCEPHALITIS|CEREBRAL|PERINATAL|FEBRILE|TUBERC|CYSTICERC",
    "mood illness or addiction": r"DEP\w*RES|ANXI|STRESS|ADDICT|ALCOHOL|INSOMN|\bOCD|PANIC|AGIT",
}
FORBID = r"\bGTCS\b|TONIC|SEIZ|SEIU|SEIR|SIZURE|\bSD\b|\bCPS\b|EPILEP|\bPNES\b|\bPNED\b|SYNCOP|PSEUDO|PSUEDO|\bJME\b|\bMJ\b|CONVULS|\bFITS\b|DISSOC|CONVERSION|PSYCHOG|\bTIA\b|\bICTAL|FOCAL|PARTIAL|GENERALI[SZ]"
up = lambda v: re.sub(r"\s+", " ", str(v if v is not None else "")).strip().upper()
NM = (
    lambda s: s in ("", "-", "NA", "N/A", "NONE", "FALSE")
    or s.startswith("NOT MENT")
    or s.startswith("NOT MENTI")
)
num = lambda s: float(s) if s else np.nan
import numpy as np


def years(v, eeg, age):
    """years since the first episode"""
    if isinstance(v, D.datetime):
        return max(0, (eeg - v.date()).days / 365.25) if eeg else np.nan
    s = up(v)
    if NM(s):
        return np.nan
    if re.search(r"CHILDHOOD|BIRTH|NIRTH", s):
        return max(0, age - 4) if "CHILD" in s else age
    ds = dates(s)
    if ds and eeg:
        return max(0, min([(eeg - x).days / 365.25 for x in ds], key=lambda q: (q < 0, q)))
    m = re.search(r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\w*[ ,]*(20\d\d)", s)
    if m and eeg:
        return max(
            0,
            (
                eeg
                - D.date(
                    int(m.group(2)),
                    "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split().index(m.group(1)) + 1,
                    15,
                )
            ).days
            / 365.25,
        )
    if re.search(r"OF AGE|AGE OF|WHEN (HE|SHE|PATIENT)", s):
        x = re.search(r"\d+\.?\d*", s)
        return max(0, age - float(x.group())) if x else np.nan
    if "FEW" in s:
        return 0.25 if "MONTH" in s else 0.01 if "DAY" in s else 3 if "YEAR" in s else np.nan
    s = s.replace("ONE", "1").replace("TWO", "2")
    t = 0
    hit = False
    for x, h, u in re.findall(r"(\d+\.?\d*)(?:\s*-\s*\d+)?\s*(AND HALF|\d/\d)?\s*(Y|MO|WE|D|HR|HOUR)", s):
        t += (float(x) + 0.5 * bool(h)) * dict(Y=1, MO=1 / 12, WE=7 / 365, D=1 / 365, HR=0, HOUR=0)[u]
        hit = True
    if hit:
        return t
    x = re.fullmatch(r"(?:SINCE )?(20\d\d|19\d\d)", s)
    return max(0, eeg.year - int(x.group(1))) if x and eeg else np.nan


def since(v, S, H):
    """days between the last episode and the EEG"""
    s = up(v)
    if NM(s):
        return np.nan
    for E in (S, H):
        L = [(a - b).days for a in E for b in dates(v)]
        L = [x for x in L if 0 <= x < 9000]
        if L:
            return min(L)
    if "TODAY" in s:
        return 0
    if re.search(r"YE\w*STERDAY", s):
        return 1
    s = re.sub(r"\bONE\b|^I\b|^(LAST )?(?=MONTH|WEEK)", "1 ", s)
    s = s.replace("FEW", "3")
    m = re.match(r"(?:SINCE |CONTINUOUS SINCE )?(\d+\.?\d*)\D{0,14}?\d*\s*(DAY|WEEK|MO|Y)", s)
    return float(m.group(1)) * dict(DAY=1, WEEK=7, MO=30, Y=365)[m.group(2)] if m else np.nan


def permonth(v):
    s = up(v)
    if NM(s) or isinstance(v, D.datetime):
        return np.nan
    n = [float(x) for x in re.findall(r"\d+\.?\d*", s.split("IN ")[0])]
    n = np.mean(n[:2]) if n else 1
    if re.search(r"DAILY|(PER|/|A|IN) ?DAY", s):
        return min(n, 20) * 30
    if re.search(r"(PER|/|IN A|A) ?WEEK|WEEKLY", s):
        return n * 4.3
    m = re.search(r"IN #?(\d+)\s*(?:-\s*\d+)?\s*(DAY|MON|YEAR|YR)", s)
    if m:
        return n / max(float(m.group(1)) * dict(DAY=1 / 30, MON=1, YEAR=12, YR=12)[m.group(2)], 0.03)
    if re.search(r"(PER|/|A|IN) ?(YEAR|YR)|YEARLY", s):
        return n / 12
    if re.search(r"MONTH", s) and not s.startswith("EVERY"):
        return n
    m = re.match(r"EVERY (\d+)", s)
    return 1 / float(m.group(1)) if m and "MONTH" in s else np.nan


if __name__ == "__main__":
    U = pd.read_csv(REPO / "data/union.csv", keep_default_na=False)
    link = json.load(open(REPO / "data/private/link.json"))
    K = {}
    for r in U.itertuples():
        K.setdefault((r.center, r.y, norm(patient(r.center, Path(link[r.rec]).stem))), (r.pid, []))[1].append(
            link[r.rec]
        )
    import hashlib

    R = REPO / "data/private"
    salt = (R / "salt").read_text()
    for o in json.load(open(R / "server_matches.json")):
        K[o["c"], o["y"], o["id"]] = (
            "L" + hashlib.sha256(f"{salt}{o['c']}{o['id']}{o['y']}".encode()).hexdigest()[:11],
            [str(R / "locked_test_2/raw" / o["path"][len(SERVER) :])],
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
                or (k := (c, y, norm(patient(c, str(r[4]).strip())))) not in K
                or K[k][0] in O
            ):
                continue
            g = lambda n: r[C[n]] if C[n] < len(r) else None
            H = [x for x in map(header, K[k][1]) if x]
            S = dates(g("eeg"))
            eeg = max(H) if H else S[0] if S else None
            m = re.search(r"\d+\.?\d*", up(g("age")))
            age = float(m.group()) if m else np.nan
            age = age / 12 if "MONTH" in up(g("age")) else age
            p, co = up(g("pres")), up(g("com"))
            pc = re.sub(FORBID, " ", p)
            blank, cb = NM(p), NM(co) or co == ""
            yr = years(g("dur"), eeg, age)
            ls = since(g("last"), S, H)
            ld = up(g("lastdur"))
            q = {
                "age now": age,
                "female": {"F": 1.0, "M": 0.0}.get(up(g("sex"))[:1], np.nan),
                "years since first episode": np.log1p(12 * min(yr, 80)) if yr == yr else np.nan,
                "age at first episode": max(0, age - yr) if yr == yr else np.nan,
                "days since last episode": np.log1p(min(ls, 3650)) if ls == ls else np.nan,
                "several episodes together": (
                    1.0 if re.search("CLUSTER|MULTI|TWO|STATUS", ld) else 0.0 if "SINGLE" in ld else np.nan
                ),
                "episodes per month": np.log1p(permonth(g("freq"))),
            }
            txt = pc + " ; " + ("" if cb else re.sub(FORBID, " ", co))
            q |= {n: np.nan if blank else float(bool(re.search(x, pc))) for n, x in SYM.items()}
            q |= {n: np.nan if cb else float(bool(re.search(x, txt))) for n, x in COMQ.items()}
            fd = up(g("find"))
            scan = 1.0 if re.search("ABNORM|LESION|GLIOSIS", fd) else 0.0 if fd == "NORMAL" else np.nan
            O[K[k][0]] = dict(
                q=q,
                scan=scan,
                chk={
                    "description blank": float(blank),
                    "description length": float(0 if blank else len(p)),
                    "forbidden words": float(bool(re.search(FORBID, p))),
                    **{f"blank: {n}": float(v != v) for n, v in q.items() if n not in SYM and n not in COMQ},
                    "blank: illnesses": float(cb),
                    "scan not done": float(scan != scan),
                },
                type=up(g("type")),
                dx=up(g("dx")),
            )
    import sys
    from pooled import everyone

    d, _ = everyone()
    miss = [p for p in d.pid if p not in O]
    print(
        "patients",
        len(d),
        "without a spreadsheet row",
        len(miss),
        d[d.pid.isin(miss)].groupby(["center", "y"]).size().to_dict(),
    )
    QN = list(next(iter(O.values()))["q"])
    CN = list(next(iter(O.values()))["chk"])
    e = lambda k, N: np.array(
        [[O[p][k][n] for n in N] if p in O else [np.nan] * len(N) for p in d.pid], float
    )
    X, CK = e("q", QN), e("chk", CN)
    scan = np.array([O[p]["scan"] if p in O else np.nan for p in d.pid])
    ty = np.array([O[p]["type"] if p in O else "" for p in d.pid])
    dx = np.array([O[p]["dx"] if p in O else "" for p in d.pid])
    pickle.dump(
        dict(pid=d.pid.to_numpy(), X=X, names=QN, chk=CK, chk_names=CN, scan=scan, type=ty, dx=dx),
        open(R / "questions.pkl", "wb"),
    )
    y, c = d.y.to_numpy(), d.center.to_numpy().astype(str)
    print(
        pd.DataFrame(
            {
                f"{h[:2]}{'EM'[v == 0]}": np.nanmean(
                    np.where(np.isin(np.array(QN), QN[2:5] + ["episodes per month"]), X, X)[
                        (c == h) & (y == v)
                    ],
                    0,
                )
                for h in ("IHBAS", "MAX")
                for v in (1, 0)
            }
            | {"known": (~np.isnan(X)).mean(0)},
            index=QN,
        )
        .round(2)
        .to_string()
    )
    print(
        pd.DataFrame(
            {
                f"{h[:2]}{'EM'[v == 0]}": np.nanmean(CK[(c == h) & (y == v)], 0)
                for h in ("IHBAS", "MAX")
                for v in (1, 0)
            },
            index=CN,
        )
        .round(2)
        .to_string()
    )
