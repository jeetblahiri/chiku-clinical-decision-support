"""EDF -> at most 60 clean 10-s windows per recording, float16 microvolts at 200 Hz."""

import csv, json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from edf import WIN, condition, segments

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/windows"
SKIP, SPAN, K = 60, 1800, 60


def one(a):
    rid, path = a
    try:
        segs, mask = segments(path, SKIP + SPAN)
        if mask is None:
            return rid, dict(err="fewer than 16 sites")
        W, t = [], 0.0
        for x, fs in segs:
            y = np.clip(condition(x, fs), -3000, 3000)
            s = max(0, int((SKIP - t) * 200)) if t < SKIP else 0
            t += x.shape[1] / fs
            n = max(0, (y.shape[1] - s) // WIN)
            if n:
                W.append(y[:, s : s + n * WIN].reshape(19, n, WIN).transpose(1, 0, 2))
        if not W:
            return rid, dict(err="too short")
        W = np.concatenate(W)
        rms = np.sqrt((W**2).mean(-1))[:, mask]
        good = np.flatnonzero(((rms > 0.5) & (rms < 250)).all(1))
        if len(good) < 6:
            return rid, dict(err="fewer than 6 clean windows", total=len(W), good=len(good))
        pick = good[np.unique(np.linspace(0, len(good) - 1, min(K, len(good))).round().astype(int))]
        np.save(OUT / f"{rid}.npy", W[pick].astype(np.float16))
        return rid, dict(
            n=len(pick),
            total=len(W),
            good=len(good),
            fs=fs,
            segs=len(segs),
            mask=mask.tolist(),
            rms=float(np.median(rms[good])),
        )
    except Exception as e:
        return rid, dict(err=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    link = json.load(open(REPO / "data/private/link.json"))
    todo = [
        (r["rec"], link[r["rec"]])
        for r in csv.DictReader(open(REPO / "data/cohort.csv"))
        if r["exclude"] not in ("both labels", "duplicate")
    ]
    f = REPO / "data/windows_index.json"
    info = json.load(open(f)) if f.exists() else {}
    todo = [t for t in todo if "n" not in info.get(t[0], {})]
    with ProcessPoolExecutor(7) as ex:
        for i, j in enumerate(as_completed([ex.submit(one, t) for t in todo])):
            r, d = j.result()
            info[r] = d
            if i % 100 == 0:
                print(i, len(todo), flush=True)
                json.dump(info, open(f, "w"))
    json.dump(info, open(f, "w"))
    bad = {k: v for k, v in info.items() if "err" in v}
    print("ok", len(info) - len(bad), "failed", len(bad))
    for k, v in bad.items():
        print("  ", k, v)
