"""The frozen tool on Medicade, read with the app's own code. python holdout.py -> data/private/holdout.pkl, results/holdout.txt"""

import json, os, pickle, sys, warnings

warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sklearn.metrics import roc_auc_score as ra
from chiku_support import decision as model


def one(a):
    import torch
    from chiku_support import signals

    torch.set_num_threads(1)
    r, p = a
    b = open(p, "rb").read(256)
    m = dict(
        rec=r,
        start=b[168:184].decode(),
        sec=float(b[236:244]) * float(b[244:252]),
        name="".join(b[8:88].decode("latin1").split()[3:]).upper(),
        sex=b[8:88].decode("latin1").split()[1],
    )
    try:
        F, bg, info = signals.features(p)
        return m | dict(F=F, bg=bg, **info)
    except signals.Problem as e:
        return m | dict(err=str(e))


if __name__ == "__main__":
    d = pd.read_csv(REPO / "data/cohort.csv", keep_default_na=False)
    d = d[(d.center == "Medicade") & (d.exclude == "")]
    L = json.load(open(REPO / "data/private/link.json"))
    f = REPO / "data/private/holdout.pkl"
    if not f.exists():
        with ProcessPoolExecutor(6) as ex:
            R = list(ex.map(one, [(r, L[r]) for r in d.rec]))
        pickle.dump(R, open(f, "wb"))
        os.chmod(f, 0o600)
    R = {r["rec"]: r for r in pickle.load(open(f, "rb"))}
    P = dict(np.load(REPO / "weights/decision_model.npz"))
    print("recordings", len(d), "refused", [R[r]["err"] for r in d.rec if "err" in R[r]])
    az = lambda t: "".join(q for q in t.upper() if q.isalpha())
    head = lambda p: az("".join(open(p, "rb").read(88)[8:].decode("latin1").split()[3:]))
    D = pd.read_csv(REPO / "data/cohort.csv", keep_default_na=False)
    known = {head(L[r]) for r in D[D.center != "Medicade"].rec}
    k = [r for r in d.rec if "err" not in R[r]]
    T = pd.DataFrame(
        [
            dict(
                pid=q,
                y=v,
                rec=r,
                same=az(R[r]["name"]) in known and len(az(R[r]["name"])) > 3,
                sex=float(R[r]["sex"] == "F"),
                length=R[r]["sec"],
                clean=R[r]["clean"],
                power=float(R[r]["bg"][0]),
                theta=float(R[r]["bg"][2]),
                hour=int(R[r]["start"][8:10]) + int(R[r]["start"][11:13]) / 60,
                day=int(R[r]["start"][3:5]) * 31 + int(R[r]["start"][:2]),
            )
            for r, q, v in zip(d.rec, d.pid, d.y)
            if r in k
        ]
    )
    E = {
        n: np.array([R[r]["F"][n] @ P["w_" + n] + P["b_" + n] for r in T.rec])
        for n in ("chiku", "panel", "lag", "first")
    }
    for a, ks in model.MODES.items():
        T["EEG, " + a] = sum(E[n] / P[a + "_se"][j] * P[a + "_coef"][8 + j] for j, n in enumerate(ks))
    for n, t in (("chiku", "Chiku alone"), ("panel", "panel alone"), ("lag", "connectivity alone")):
        T[t] = E[n]
    A = T.drop(columns="rec").groupby("pid").mean()
    A.y = A.y.astype(int)
    T.to_pickle(REPO / "data/private/holdout_scores.pkl")
    print("patients", A.y.value_counts().to_dict(), "same name", A[A.same > 0].y.tolist())
    g = np.random.default_rng(0)

    def ci(M, s, au=ra):
        i1, i0 = np.flatnonzero(M.y == 1), np.flatnonzero(M.y == 0)
        b = [
            au(M.y.values[j], M[s].values[j])
            for j in (np.r_[g.choice(i1, len(i1)), g.choice(i0, len(i0))] for _ in range(2000))
        ]
        return f"{ra(M.y, M[s]):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"

    M = A[A.same == 0]
    for t, Z in (("PRIMARY SET", M), ("with the two same-name patients", A)):
        print("\n" + t, Z.y.value_counts().to_dict())
        [
            print(f"  {s:22} {ci(Z, s)}")
            for s in ("EEG, full", "EEG, quick", "Chiku alone", "panel alone", "connectivity alone")
        ]
    print("\nSHORTCUTS alone (high = epilepsy)")
    [print(f"  {s:22} {ci(M, s)}") for s in ("length", "clean", "power", "theta", "hour", "day", "sex")]
    print(
        "rank correlation of EEG, full with",
        M[["EEG, full", "power", "theta", "length", "clean", "day"]]
        .corr("spearman")
        .iloc[0, 1:]
        .round(2)
        .to_dict(),
    )

    def pair(M, s, v):
        a, b = M[M.y == 1], M[M.y == 0]
        near = np.abs(a[v].values[:, None] - b[v].values) < 0.5 * M[v].std()
        w = (a[s].values[:, None] > b[s].values) + 0.5 * (a[s].values[:, None] == b[s].values)
        return w[near].mean() if near.any() else np.nan, near.sum()

    for v in ("power", "length", "day"):
        for s in ("EEG, full", "EEG, quick", "Chiku alone", "panel alone"):
            b = [
                pair(
                    pd.concat(
                        [
                            M[M.y == 1].sample(frac=1, replace=True, random_state=q),
                            M[M.y == 0].sample(frac=1, replace=True, random_state=q + 9999),
                        ]
                    ),
                    s,
                    v,
                )[0]
                for q in range(1000)
            ]
            x, n = pair(M, s, v)
            print(
                f"  pairs of similar {v:7} {s:12} {x:.3f} [{np.nanpercentile(b, 2.5):.3f}, {np.nanpercentile(b, 97.5):.3f}] pairs {n}"
            )
    print("\nCUT-OFFS, EEG only (all answers not known)")
    for a, ks in model.MODES.items():
        e = {j: M.index.map(T.assign(q=E[n]).groupby("pid").q.mean()) for j, n in enumerate(ks)}
        for h, nm in (("0", "IHBAS"), ("1", "MAX")):
            for own in (0, 1):
                q = {k_: v.copy() for k_, v in P.items()}
                if own:
                    q[a + "_ce"][int(h)] = [np.mean(e[j]) for j in e]
                z = np.array(
                    [
                        model.predict(
                            {
                                **q,
                                **{"w_" + n: np.zeros(1) for n in ks},
                                **{"b_" + n: e[j][i] for j, n in enumerate(ks)},
                            },
                            [np.nan] * 8,
                            {n: np.zeros(1) for n in ks},
                            h,
                            a,
                        )["zone"]
                        for i in range(len(M))
                    ]
                )
                print(
                    f"  {a:5} {nm:5} settings, {'own centre' if own else 'unchanged ':10}",
                    {
                        x: f"{(z == x).mean():.2f} of patients, {M.y.values[z == x].mean() if (z == x).any() else 0:.2f} epilepsy"
                        for x in ("epilepsy", "unclear", "away")
                    },
                    f"| answered: sens {np.mean(z[(M.y == 1) & (z != 'unclear')] == 'epilepsy'):.2f} spec {np.mean(z[(M.y == 0) & (z != 'unclear')] == 'away') if ((M.y == 0) & (z != 'unclear')).any() else np.nan:.2f}",
                )
    print(
        "\nADDED AFTER SEEING THE DATE RESULT (not planned): does the score drift with date inside one diagnosis?"
    )
    for v, nm in ((1, "epilepsy"), (0, "mimickers")):
        Z = M[M.y == v]
        print(
            f"  {nm:9} n {len(Z)} rank correlation with date: score {Z['EEG, full'].corr(Z.day, 'spearman'):+.2f}, power {Z.power.corr(Z.day, 'spearman'):+.2f} | months",
            T[T.pid.isin(Z.index)]
            .groupby("pid")
            .day.first()
            .floordiv(31)
            .value_counts()
            .sort_index()
            .to_dict(),
        )
    from sklearn.linear_model import LogisticRegression as LR

    X = M[["EEG, full", "day", "power"]]
    X = (X - X.mean()) / X.std()
    B = {n: [] for n in ("day", "power")}
    for q in range(1000):
        i = g.integers(0, len(M), len(M))
        for n in B:
            B[n].append(LR(C=1e3).fit(X[["EEG, full", n]].values[i], M.y.values[i]).coef_[0, 0])
    for n in B:
        print(
            f"  log-odds per SD of the score, beside {n}: {LR(C=1e3).fit(X[['EEG, full', n]], M.y).coef_[0, 0]:+.2f} [{np.percentile(B[n], 2.5):+.2f}, {np.percentile(B[n], 97.5):+.2f}]"
        )
