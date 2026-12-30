"""Candidate corrected models, everything chosen inside training folds. python final_fix.py"""

import warnings

warnings.filterwarnings("ignore")
from engine2 import *

KS = [
    "size:chiku_t2_distill",
    "size:chiku_t3_distill",
    "size:chiku_s_muon",
    "size:chiku_s_adamw",
    "size:chiku_m_muon",
    "panel",
    "lag",
]
if __name__ == "__main__":
    d, _ = everyone()
    y, c = d.y.to_numpy(), d.center.to_numpy().astype(str)
    FO = parts(d)
    W = pickle.load(open(REPO / "results/pooled.pkl", "rb"))
    R = {}
    with ProcessPoolExecutor(6) as ex:
        for k, r, f, s, t in ex.map(
            inner,
            [(k, r, f, tr, te, y, c) for k in KS for r in range(5) for f, (tr, te) in enumerate(FO[r])],
            chunksize=3,
        ):
            R[k, r, f] = s, t
    pickle.dump(R, open(REPO / "results/final_fix_inner.pkl", "wb"))
    P = {
        n: np.zeros((5, len(y)))
        for n in ("larger Chiku, chosen in training", "background panel", "larger Chiku + panel")
    }
    won = {}
    for r in range(5):
        for f, (tr, te) in enumerate(FO[r]):
            q = {
                k: np.mean([ra(y[tr][c[tr] == h], R[k, r, f][0][c[tr] == h]) for h in ("IHBAS", "MAX")])
                for k in KS[:5]
            }
            b = max(q, key=q.get)
            won[b] = won.get(b, 0) + 1
            a = R[b, r, f][1] / R[b, r, f][0].std()
            pn = np.mean([R[k, r, f][0] for k in KS[5:]], 0), np.mean([R[k, r, f][1] for k in KS[5:]], 0)
            P["larger Chiku, chosen in training"][r, te] = a
            P["background panel"][r, te] = pn[1] / pn[0].std()
            P["larger Chiku + panel"][r, te] = a + pn[1] / pn[0].std()
    print("encoder chosen", won)
    z = lambda p: np.stack([zs(v, c) for v in p])
    X = {k: z(v) for k, v in P.items()}
    ch = np.stack(
        [np.mean([zs(W[f"tuh_distill_r{i}", "mean3"][r], c) for i in range(3)], 0) for r in range(5)]
    )
    sm = z(W["raw", "SME"])
    X = {"Chiku 122K": ch, "SME": sm} | X | {"larger Chiku + panel + SME": X["larger Chiku + panel"] + sm / 2}
    pickle.dump(X, open(REPO / "results/final_fix.pkl", "wb"))
    table(X, ch, d, "corrected models (difference from Chiku 122K)", "final_fix")
    L = pd.read_csv(REPO / "data/lock.csv", keep_default_na=False).set_index("pid")
    st = L.study.reindex(d.pid).fillna(0).to_numpy(int) == 1
    print(
        pd.DataFrame(
            {
                k: [
                    np.mean([ra(y[m & (c == h)], s[m & (c == h)]) for s in v])
                    for m in (st, np.ones(len(y), bool))
                    for h in ("IHBAS", "MAX")
                ]
                for k, v in X.items()
            },
            index=["IHBAS study", "MAX study", "IHBAS all", "MAX all"],
        )
        .T.round(3)
        .to_string()
    )
