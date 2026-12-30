"""Train the decision model of the tool: check it on the study folds, then fit it on all patients.

python fit_tool.py -> weights/decision_model.npz, weights/decision_card.json (no patient rows)
"""

import json, sys, time, pickle, warnings

warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision import Q, QN, FO, K, y, c, S, REPO, bt, np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as ra
from sklearn.model_selection import StratifiedKFold
from ridge_ import ridge, balance
from chiku_support import decision as model, encoder

HOSP = ("0", "1")
W = REPO / "weights"
J = [QN.index(q) for q in model.QUESTIONS]
X = Q["X"][:, J]
PN = np.load(REPO / "data/panel.npz")
po = {str(p): i for i, p in enumerate(PN["pid"])}
ii = [po[str(p)] for p in Q["pid"]]


def fit(X, F, y, c, seed=0):
    """X [n,8] answers (nan = not known), F feature blocks -> parameters, no patient rows kept"""
    cell = np.char.add(c, y.astype(str))
    P = {}
    S = {}

    def line(A, i):
        mu, sd, w, q = ridge(A[i], y[i], c[i], seed)
        v = w / sd
        b = q - mu @ v
        s = A[i] @ v + b
        return v / s.std(), (b - s.mean()) / s.std()

    for k, A in F.items():
        # "first": learned on whole recordings (F["whole"]), read on the first 10 s only
        if k == "whole":
            continue
        A = A.astype(float)
        L = F["whole"].astype(float) if k == "first" else A
        s = np.zeros(len(y))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=seed + (100 if k == "first" else 0)).split(
            L, cell
        ):
            v, q = line(L, a)
            s[b] = A[b] @ v + q
        v, q = line(L, np.arange(len(y)))
        d = s.std()
        P["w_" + k], P["b_" + k] = v / d, q / d
        S[k] = s / d

    def prep(X, S, i):
        """fill, centre and scale learned on rows i"""
        fill = np.stack([np.where(np.isnan(m := np.nanmean(X[i][c[i] == h], 0)), 0, m) for h in HOSP])
        Z = np.where(np.isnan(X), fill[c.astype(int)], X)
        cen = np.stack([Z[i][c[i] == h].mean(0) for h in HOSP])
        sd = (Z - cen[c.astype(int)])[i].std(0) + 1e-6
        ce = np.stack([S[i][c[i] == h].mean(0) for h in HOSP])
        se = (S - ce[c.astype(int)])[i].std(0) + 1e-6
        return dict(fill=fill, cen=cen, sd=sd, ce=ce, se=se)

    def design(X, S, h, q):
        h = h.astype(int)
        Z = np.where(np.isnan(X), q["fill"][h], X)
        return np.c_[np.clip((Z - q["cen"][h]) / q["sd"], -4, 4), (S - q["ce"][h]) / q["se"]]

    for arm, ks in model.MODES.items():
        E = np.stack([S[k] for k in ks], 1)
        al = np.arange(len(y))
        s = np.zeros(len(y))
        go = lambda i, j: (
            lambda q: (lambda m: (m, m.decision_function(design(X[j], E[j], c[j], q)), q))(
                LR(C=0.03, max_iter=1000).fit(
                    design(X[i], E[i], c[i], q), y[i], sample_weight=balance(c[i], y[i])
                )
            )
        )(prep(X, E, i))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(E, cell):
            s[b] = go(a, b)[1]
        m, _, q = go(al, al)
        P |= {f"{arm}_{k}": v for k, v in q.items()}
        P[arm + "_coef"], P[arm + "_int"] = m.coef_[0], m.intercept_[0]
        cal = np.zeros((2, 4))
        for h in HOSP:  # calibration, balanced cut and the width of the unclear zone, per hospital
            i = c == h
            g = LR(C=1e3).fit(s[i][:, None], y[i])
            u = np.sort(s[i])
            q1, q0 = np.sort(s[i][y[i] == 1]), np.sort(s[i][y[i] == 0])
            th = u[
                np.argmax(np.minimum(1 - np.searchsorted(q1, u) / len(q1), np.searchsorted(q0, u) / len(q0)))
            ]
            d = np.sort(np.abs(s[i] - th))
            cal[int(h)] = g.coef_[0, 0], g.intercept_[0], th, d[int(len(d) * 0.3)]
        P[arm + "_cal"] = cal
    P["base"] = np.array([y[c == h].mean() for h in HOSP])
    P["age"] = np.nanquantile(X[:, 1], (0.01, 0.99))
    return P


def blocks():
    return dict(
        chiku=np.load(REPO / "data/size_chiku_t2_distill.npz")["X"],
        panel=PN["panel"][ii],
        lag=PN["lag"][ii],
        whole=np.load(REPO / "data/site/feat_T0_hosp.npz")["X"],
        first=np.load(REPO / "data/private/first_window_T0.npy"),
    )


def job(a):
    r, f = a
    F = blocks()
    tr, te = np.flatnonzero((FO[r] != f) & K), np.flatnonzero((FO[r] == f) & K)
    P = fit(X[tr], {k: v[tr] for k, v in F.items()}, y[tr], c[tr], r)
    return (
        r,
        te,
        {
            arm: [model.predict(P, X[i], {k: F[k][i] for k in model.MODES[arm]}, c[i], arm) for i in te]
            for arm in model.MODES
        },
    )


def first():
    f = REPO / "data/private/first_window_T0.npy"
    if not f.exists():
        H = np.load(S / "hosp.npy", mmap_mode="r")
        M = np.load(S / "hosp_meta.npz")["mask"]
        np.save(
            f, np.stack([encoder.embed(H[i, :1].astype(np.float32) / 10, M[i])[0] for i in range(len(y))])
        )


if __name__ == "__main__":
    t = time.time()
    first()
    R, Z, PR = {}, {}, {}
    with ProcessPoolExecutor(7) as ex:
        for r, te, o in ex.map(job, [(r, f) for r in range(5) for f in range(5)]):
            for arm, v in o.items():
                R.setdefault(arm, np.zeros((5, len(y))))[r, te] = [q["score"] for q in v]
                Z.setdefault(arm, np.full((5, len(y)), "", object))[r, te] = [q["zone"] for q in v]
                PR.setdefault(arm, np.zeros((5, len(y))))[r, te] = [q["p"] for q in v]
    full = ~np.isnan(X).any(1) & (np.nan_to_num(Q["chk"][:, 0], nan=1) == 0)
    card = dict(patients={"IHBAS": int((K & (c == "0")).sum()), "MAX": int((K & (c == "1")).sum())}, arms={})
    for arm in R:
        b = {h: bt(R, arm, h).mean(0) for h in "01"}
        m = (b["0"] + b["1"]) / 2
        print(
            f"{arm:6} all patients IHBAS {b['0'][0]:.3f} MAX {b['1'][0]:.3f} mean {m[0]:.3f} | all 8 answered",
            [
                round(np.mean([ra(y[i], s[i]) for s in R[arm]]), 3)
                for i in [np.flatnonzero(K & full & (c == h)) for h in "01"]
            ],
        )
        A = card["arms"][arm] = {}
        for h, n in zip("01", ("IHBAS", "MAX")):
            i = K & (c == h)
            A[n] = {
                z: dict(
                    share=float(np.mean([(Z[arm][r][i] == z).mean() for r in range(5)])),
                    epilepsy=float(np.mean([y[i & (Z[arm][r] == z)].mean() for r in range(5)])),
                )
                for z in ("epilepsy", "unclear", "away")
            }
            T = max(20, int(0.1 * i.sum()))
            O = [np.argsort(PR[arm][r][i]) for r in range(5)]
            A[n]["limits"] = [
                float(np.mean([y[i][o[:T]].mean() for o in O])),
                float(np.mean([y[i][o[-T:]].mean() for o in O])),
            ]
            print(
                "   ",
                n,
                "start",
                round(y[i].mean(), 2),
                {
                    z: (round(v["share"], 2), round(v["epilepsy"], 2))
                    for z, v in A[n].items()
                    if z != "limits"
                },
                "| limits of the shown chance",
                np.round(A[n]["limits"], 2),
                "| arrow against the label:",
                round(
                    np.mean(
                        [
                            ((Z[arm][r][i] == "epilepsy") & (PR[arm][r][i] < y[i].mean())).mean()
                            + ((Z[arm][r][i] == "away") & (PR[arm][r][i] > y[i].mean())).mean()
                            for r in range(5)
                        ]
                    ),
                    4,
                ),
            )
    np.savez(
        REPO / "data/private/prototype_cv.npz",
        **{f"{a}_{n}": v.astype(float) for a in R for n, v in (("p", PR[a]), ("score", R[a]))},
    )
    F = blocks()
    k = np.flatnonzero(K)
    P = fit(X[k], {a: v[k] for a, v in F.items()}, y[k], c[k], 0)
    B = np.load(REPO / "data/private/brain.npz")["F"].mean(2)
    P["ref"] = np.stack(
        [np.nanquantile(B[K & (y == 0) & (c == h)][:, [0, 2, 6, 7]], np.linspace(0, 1, 41), 0) for h in "01"]
    )
    np.savez(W / "decision_model.npz", **P)
    card["age"] = [float(v) for v in P["age"]]
    json.dump(card, open(W / "decision_card.json", "w"), indent=1)
    w = P["full_coef"]
    print("final weights", dict(zip(model.QUESTIONS + ["Chiku", "panel", "connectivity"], w.round(2))))
    print(
        "age range",
        P["age"],
        "| 10-s weights",
        P["quick_coef"][-1].round(2),
        "|",
        round(time.time() - t),
        "s",
    )
