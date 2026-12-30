"""Paired patient bootstrap over saved predictions: AUCs, operating points, subgroups, label permutation."""

import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO, balance, cauc, cohort, operating, patients, youden

B = 2000
rng = np.random.default_rng(0)
fam = (
    lambda m: m.split(":")[0].split("+")[0].split("@")[0].rsplit("_r", 1)[0]
    + ("@amp" if "@amp" in m else "")
    + ("+age_sex" if "+" in m else "")
    + (":" + m.split(":")[1] if ":" in m else "")
)


def cross_fit(g):
    """Fine-tuned models: epoch and thresholds for a fold come from the held-out scores of the other folds; all folds for
    Medicade; the last epoch for cross-hospital runs."""
    g = g[g.epoch > 0]
    last, cv, out = g.epoch.max(), g[g.split == "cv"], []
    for (sp, k), h in g.groupby(["split", "fold"]):
        if ">" in sp:
            out.append(h[h.epoch == last].assign(t=np.nan, t90=np.nan))
            continue
        o = cv[cv.fold != k] if sp == "cv" else cv
        e = max(
            sorted(o.epoch.unique()),
            key=lambda e: cauc(*(o[o.epoch == e][v].to_numpy() for v in ("y", "p", "center"))),
        )
        o = o[o.epoch == e]
        y, p = o.y.to_numpy(), o.p.to_numpy()
        out.append(
            h[h.epoch == e].assign(
                t=youden(y, p, balance(o.center.to_numpy(), y)), t90=np.quantile(p[y == 1], 0.1)
            )
        )
    return pd.concat(out)


def table():
    R = pd.read_csv(REPO / "results/probe_predictions.csv.gz")
    ft = [
        cross_fit(pd.read_csv(f).assign(labels="strict")) for f in sorted((REPO / "results").glob("ft_*.csv"))
    ]
    R = pd.concat([R] + ft)
    R["family"] = R.model.map(fam)
    return R[R.labels == "strict"], R[R.labels == "filed"]


def mat(R, split):
    """patients x (family, run) scores; run = encoder seed x CV repeat."""
    r = R[R.split == split]
    r = r.assign(run=r.model + "#" + r.rep.astype(str))
    y = r.drop_duplicates("pid").set_index("pid")[["y", "center"]].sort_index()
    return (
        {
            f: g.pivot(index="pid", columns="run", values="p").reindex(y.index).to_numpy()
            for f, g in r.groupby("family")
        },
        y.y.to_numpy(),
        y.center.to_numpy(),
        y.index,
    )


def wauc(P, y, W):
    """Weighted AUC for every column of P and every weight row of W. -> [boot, col]"""
    out = np.empty((len(W), P.shape[1]))
    for k in range(P.shape[1]):
        r = np.unique(P[:, k], return_inverse=True)[1]
        n = r.max() + 1
        pos = np.stack([np.bincount(r, w * y, n) for w in W])
        neg = np.stack([np.bincount(r, w * (1 - y), n) for w in W])
        out[:, k] = ((np.cumsum(neg, 1) - neg / 2) * pos).sum(1) / pos.sum(1) / neg.sum(1)
    return out


def boots(y, c):
    W = np.ones((B + 1, len(y)))
    for a in np.unique(c):
        for k in (0, 1):
            m = np.flatnonzero((c == a) & (y == k))
            W[1:, m] = rng.multinomial(len(m), np.ones(len(m)) / len(m), B)
    return W


def aucs(M, y, c, sel=None):
    sel = np.ones(len(y), bool) if sel is None else sel
    W = boots(y[sel], c[sel])
    out = {}
    for f, P in M.items():
        if np.isnan(P[sel]).any():
            continue
        out[f] = np.mean(
            [
                wauc(P[sel & (c == a)], y[sel & (c == a)], W[:, c[sel] == a]).mean(1)
                for a in np.unique(c[sel])
            ],
            0,
        )
    return out


ci = lambda v: f"{v[0]:.3f} [{np.quantile(v[1:], .025):.3f}, {np.quantile(v[1:], .975):.3f}]"


def main():
    S, Fd = table()
    rows, diff = [], []
    pairs = [
        ("tuh_distill", "random"),
        ("tuh_distill", "power"),
        ("tuh_distill", "analytic"),
        ("tuh_distill", "age_sex"),
        ("tuh_distill+age_sex", "age_sex"),
        ("tuh_distill", "recording"),
        ("exposed_distill", "tuh_distill"),
        ("tuh_M", "tuh_distill"),
        ("tuh_distill@amp", "tuh_distill"),
        ("tuh_distill@amp", "random@amp"),
        ("tuh_distill@amp", "power@amp"),
    ]
    pairs += [("tuh_distill:clinic", b) for b in ("power", "age_sex", "recording", "tuh_distill:full")]
    pairs += (
        [(f"tuh_distill:{m}", "tuh_distill") for m in ("head", "last1", "last2", "lora_c", "clinic", "full")]
        + [(f"tuh_distill:{m}", f"random:{m}") for m in ("head", "clinic")]
        + [("tuh_distill:clinic", f"tuh_distill:{m}") for m in ("head", "last1", "last2", "lora_c")]
    )
    for lab, R in (("strict", S), ("filed", Fd)):
        for sp in ("cv", "IHBAS>MAX", "MAX>IHBAS", "external"):
            M, y, c, _ = mat(R, sp)
            A = aucs(M, y, c)
            for f, v in A.items():
                rows.append(
                    dict(
                        labels=lab,
                        split=sp,
                        family=f,
                        auc=v[0],
                        lo=np.quantile(v[1:], 0.025),
                        hi=np.quantile(v[1:], 0.975),
                    )
                )
            for a, b in pairs:
                if a in A and b in A:
                    d = A[a] - A[b]
                    diff.append(
                        dict(
                            labels=lab,
                            split=sp,
                            a=a,
                            b=b,
                            delta=d[0],
                            lo=np.quantile(d[1:], 0.025),
                            hi=np.quantile(d[1:], 0.975),
                            p=min(1, 2 * min((d[1:] <= 0).mean(), (d[1:] >= 0).mean())),
                        )
                    )
    T, D = pd.DataFrame(rows), pd.DataFrame(diff)
    T.to_csv(REPO / "results/auc.csv", index=False)
    D.to_csv(REPO / "results/differences.csv", index=False)
    pd.set_option("display.width", 200)
    print(
        T[T.labels == "strict"]
        .assign(v=lambda t: t.apply(lambda r: f"{r.auc:.3f} [{r.lo:.2f},{r.hi:.2f}]", axis=1))
        .pivot(index="family", columns="split", values="v")
        .to_string()
    )
    print(D[(D.labels == "strict")].round(3).to_string())
    # subgroups on internal CV scores
    M, y, c, pid = mat(S, "cv")
    k = pd.read_csv(REPO / "data/clinical.csv", keep_default_na=False).set_index("pid").reindex(pid)
    fa = patients(cohort()).set_index("pid").family.reindex(pid).to_numpy()
    ag = patients(cohort()).set_index("pid").age.reindex(pid).to_numpy()
    q = dict(
        all=np.ones(len(y), bool),
        drug_naive=(k.naive == "yes").to_numpy(),
        epi_naive_vs_all_mim=((k.naive == "yes") | (y == 0)).to_numpy(),
        no_discharge_normal_report=((k.ied == "no") & (k.report == "normal")).to_numpy(),
        no_discharge=(k.ied == "no").to_numpy(),
        psychogenic=(y == 1) | (fa == "psychogenic"),
        syncope=(y == 1) | (fa == "syncope/cardiac"),
        focal=(y == 0) | (fa == "focal"),
        generalised=(y == 0) | (fa == "generalised"),
        age_18_45=(ag >= 18) & (ag <= 45),
    )
    G = []
    for n, s in q.items():
        A = aucs(
            {
                f: M[f]
                for f in (
                    "tuh_distill:clinic",
                    "tuh_distill:last1",
                    "tuh_distill",
                    "tuh_distill+age_sex",
                    "random",
                    "power",
                    "age_sex",
                    "tuh_distill@amp",
                )
                if f in M
            },
            y,
            c,
            s,
        )
        G += [
            dict(
                group=n,
                epi=int(y[s].sum()),
                mim=int((1 - y[s]).sum()),
                family=f,
                auc=v[0],
                lo=np.quantile(v[1:], 0.025),
                hi=np.quantile(v[1:], 0.975),
            )
            for f, v in A.items()
        ]
    G = pd.DataFrame(G)
    G.to_csv(REPO / "results/subgroups.csv", index=False)
    print(
        G.assign(v=lambda t: t.apply(lambda r: f"{r.auc:.3f} [{r.lo:.2f},{r.hi:.2f}]", axis=1))
        .pivot(index=["group", "epi", "mim"], columns="family", values="v")
        .to_string()
    )
    # human reading of the same EEGs, alone and followed by Chiku when no discharge was seen (thresholds from training folds)
    R1 = S[(S.family == "tuh_distill") & (S.split == "cv")]
    V = []
    known = k.ied.isin(["yes", "no"]).to_numpy()
    red = (k.ied == "yes").to_numpy()

    def sesp(h, y):
        return h[y == 1].mean(), (~h[y == 0]).mean()

    V.append(("discharge seen",) + sesp(red[known], y[known]))
    for t in ("t", "t90"):
        z = []
        for _, h in R1.groupby(["model", "rep"]):
            h = h.set_index("pid").reindex(pid)
            pos = (h.p >= h[t]).to_numpy()
            z.append(sesp(pos[known], y[known]) + sesp((pos | red)[known], y[known]))
        z = np.mean(z, 0)
        V += [(f"Chiku {t}", z[0], z[1]), (f"discharge, else Chiku {t}", z[2], z[3])]
    V = pd.DataFrame(V, columns=["rule", "sens", "spec"]).assign(
        epi=int(y[known].sum()), mim=int((1 - y[known]).sum())
    )
    V.to_csv(REPO / "results/with_reading.csv", index=False)
    print(V.round(3).to_string())
    # operating points: mean over runs, thresholds from training folds
    O = []
    for (f, sp), g in S[S.t.notna()].groupby(["family", "split"]):
        for t in ("t", "t90"):
            z = [
                operating(h.y.to_numpy(), h.p.to_numpy(), h[t].to_numpy())
                | dict(brier=brier_score_loss(h.y, h.p))
                for _, h in g.groupby(["model", "rep"])
            ]
            O.append(dict(family=f, split=sp, threshold=t) | pd.DataFrame(z).mean().to_dict())
    O = pd.DataFrame(O)
    O.to_csv(REPO / "results/operating.csv", index=False)
    print(
        O[
            O.family.isin(["tuh_distill", "power", "random", "age_sex", "exposed_distill", "tuh_M"])
            | O.family.str.contains(":")
        ]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
