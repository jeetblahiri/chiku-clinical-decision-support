"""Recorder fields, length, year, age, discharges; background signals of the three groups. python healthy_checks.py"""

from settings import SERVER
import healthy as HH
from healthy import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import cross_val_predict
import brain_types as BT


def head(p):
    b = open(p, "rb").read(256)
    ns = int(b[252:256])
    q = open(p, "rb").read(256 + 256 * ns)[256:]
    f_ = lambda o, w: [q[ns * o + i * w : ns * o + (i + 1) * w].decode("latin1").strip() for i in range(ns)]
    L = [l.upper() for l in f_(0, 16)]
    i = next((i for i, l in enumerate(L) if "FP1" in l), 0)
    rd_ = float(b[244:252])
    d = b[168:176].decode("latin1")
    return dict(
        ns=ns,
        fs=int(f_(216, 8)[i]) / rd_,
        pre=f_(136, 80)[i],
        pmax=f_(112, 8)[i],
        dmax=f_(128, 8)[i],
        trans=f_(16, 80)[i],
        kind=b[192:236].decode("latin1").strip()[:5],
        year=int(d[-2:]),
        month=int(d[3:5]),
        hour=int(b[176:178]),
        dur=int(b[236:244]) * rd_ / 60,
    )


def study_files():
    import hashlib
    from window_embed import roster

    R_ = REPO / "data/private"
    link = json.load(open(R_ / "link.json"))
    salt = (R_ / "salt").read_text()
    for o in json.load(open(R_ / "server_matches.json")):
        link["L" + hashlib.sha256(f"{salt}{o['c']}{o['id']}{o['y']}".encode()).hexdigest()[:11]] = str(
            R_ / "locked_test_2/raw" / o["path"][len(SERVER) :]
        )
    pt = roster()
    return [link[pt.recs[i][0]] for i in ix]


import json

if __name__ == "__main__":
    (R, _, _, _, _), WB_ = pickle.load(open(H / "scores.pkl", "rb")), wboot()
    HH.WB = WB_
    k9 = pd.read_pickle(H / "files.pkl")
    first = k9.groupby("pid").local.first().loc[Z["pid"]]
    T = pd.DataFrame([head(p) for p in study_files()] + [head(H / "raw" / f) for f in first])
    print("sampling rate, channels by group")
    print(pd.crosstab([T.fs, T.ns, T.dmax], lab).to_string())
    print("year")
    print(pd.crosstab(T.year, lab).to_string())
    print("median minutes", [round(T.dur[lab == m].median(), 1) for m in range(3)])
    for n_, cols in (
        ("recorder settings", ["ns", "fs", "pre", "pmax", "dmax", "trans", "kind"]),
        ("recording length", ["dur"]),
        ("year and month", ["year", "month"]),
        ("hour of day", ["hour"]),
    ):
        A = np.stack(
            [
                (
                    pd.factorize(T[q_], sort=True)[0]
                    if T[q_].dtype == object or str(T[q_].dtype).startswith("str")
                    else T[q_]
                )
                for q_ in cols
            ],
            1,
        ).astype(float)
        o = {}
        for p, (a, b) in PAIR.items():
            m = np.isin(lab, (a, b))
            Y = (lab[m] == a).astype(int)
            o[p] = round(
                np.mean(
                    [
                        ra(
                            Y,
                            cross_val_predict(
                                ExtraTreesClassifier(
                                    300, min_samples_leaf=5, class_weight="balanced", random_state=s, n_jobs=4
                                ),
                                A[m],
                                Y,
                                cv=StratifiedKFold(5, shuffle=True, random_state=s),
                                method="predict_proba",
                            )[:, 1],
                        )
                        for s in range(3)
                    ]
                ),
                3,
            )
        print(f"{n_:20}", o)
    k = "Chiku + panel"
    pa = lambda m, a, b: ci(
        auc_(R, k, lambda P: pr(P, a, b), lab == a, np.flatnonzero(m & np.isin(lab, (a, b))))
    )
    yr = T.year.to_numpy()
    print("\nsame years (2022 only), EEG:", {p: pa(yr == 22, a, b) for p, (a, b) in PAIR.items()})
    print("age 15 to 50, EEG:", {p: pa((age >= 15) & (age <= 50), a, b) for p, (a, b) in PAIR.items()})
    d1 = np.quantile(T.dur[lab == 2], (0.05, 0.95))
    print(
        "similar length, EEG:",
        {p: pa(((T.dur >= d1[0]) & (T.dur <= d1[1])).to_numpy(), a, b) for p, (a, b) in PAIR.items()},
    )
    IE = (
        pd.read_csv(REPO / "data/lock.csv", keep_default_na=False)
        .set_index("pid")
        .ied.reindex(pid[ix])
        .fillna("")
        .to_numpy()
    )
    v = np.r_[np.where(IE == "yes", 1, np.where(IE == "no", 0, -1)), np.full(nh, 0)]
    print(
        "epilepsy without reported discharges v healthy:",
        pa((lab == 2) | (v == 0), 0, 2),
        "| with",
        pa((lab == 2) | (v == 1), 0, 2),
        "| n",
        int(((lab == 0) & (v == 0)).sum()),
        int(((lab == 0) & (v == 1)).sum()),
    )
    st = np.r_[
        pd.concat(
            [
                pd.read_csv(REPO / f"data/{f}.csv", keep_default_na=False)[["pid", "status"]]
                for f in ("drugs", "lock2")
            ]
        )
        .set_index("pid")
        .status.reindex(pid[ix])
        .fillna("unclear")
        .to_numpy(),
        np.full(nh, "free"),
    ]
    print(
        "drug-free epilepsy v healthy:",
        pa(st == "free", 0, 2),
        "n",
        int(((lab == 0) & (st == "free")).sum()),
        "| drug-free mimicker v healthy",
        pa(st == "free", 1, 2),
    )
    Xh = np.load(H / "hosp.npy", mmap_mode="r")
    B = np.load(REPO / "data/private/brain.npz")
    FA = B[[n_ for n_ in B.files if B[n_].ndim == 3 and len(B[n_]) == len(y)][0]][ix]
    keep = np.load

    def fh(i):
        x = Xh[i]
        np_load = np.load
        BT.np.load = lambda *a, **q: {i: x}
        try:
            return BT.feat(i)
        finally:
            BT.np.load = np_load

    FH = np.stack([fh(i) for i in range(nh)])
    FF = np.r_[FA, FH]
    C_ = np.c_[np.ones(n), AS]
    print(
        "\nbackground signals, mean over the head, age and sex removed, in SD of the healthy (95% interval)"
    )
    g = np.random.default_rng(0)
    rows = {}
    for q_, nm in enumerate(BT.FE):
        u = FF[:, q_].mean(1)
        ok = np.isfinite(u)
        e = u - C_[:, 1:] @ np.linalg.lstsq(np.c_[C_, lab == 0, lab == 1][ok], u[ok], rcond=None)[0][1:5]
        s = e[lab == 2].std()
        D_ = {}
        for a, b in ((0, 2), (1, 2), (0, 1)):
            p, h_ = e[(lab == a) & ok], e[(lab == b) & ok]
            bs = (
                np.array([g.choice(p, len(p)).mean() - g.choice(h_, len(h_)).mean() for _ in range(1000)]) / s
            )
            D_[f"{NAME[a]} - {NAME[b]}"] = (p.mean() - h_.mean()) / s, *np.quantile(bs, (0.025, 0.975))
        rows[nm] = D_
        print(
            f"  {nm:42}"
            + " | ".join(f"{k_} {v_[0]:+.2f} [{v_[1]:+.2f},{v_[2]:+.2f}]" for k_, v_ in D_.items())
        )
    pickle.dump(dict(rows=rows, F=FF, lab=lab, AS=AS, FE=BT.FE), open(H / "brain3.pkl", "wb"))
