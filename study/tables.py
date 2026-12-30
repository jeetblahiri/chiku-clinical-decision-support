"""LaTeX tables and the step-by-step figures, built only from results/*.csv and the cohort files. Missing runs show as --."""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO, cauc, cohort, patients
import figures as fg

STEPS = [
    ("random", "Untrained network, frozen", 0),
    ("tuh_distill", "Pretrained, frozen", 0),
    ("tuh_distill:head", "Head only", 0),
    ("tuh_distill:lora_c", "Partial, LoRA", 12672),
    ("tuh_distill:last1", "Partial, last block", 37872),
    ("tuh_distill:last2", "Partial, last two blocks", 75648),
    ("tuh_distill:clinic", "Full", 122448),
]
CTRL = [
    ("tuh_distill:full", "Full, plain recipe", 122448),
    ("random:head", "Head only, untrained network", 0),
    ("random:clinic", "Full, from random weights", 122448),
]
SPL = ["cv", "IHBAS>MAX", "MAX>IHBAS", "external"]
OUT = REPO / "tables"
w = lambda n, s: (OUT / f"{n}.tex").write_text(s)


def ladder():
    A = pd.read_csv(REPO / "results/auc.csv")
    A = A[A.labels == "strict"].set_index(["family", "split"])
    O = pd.read_csv(REPO / "results/operating.csv").set_index(["family", "split", "threshold"])

    def auc(f, s):
        return f"{A.auc[f, s]:.3f} ({A.lo[f, s]:.2f}--{A.hi[f, s]:.2f})" if (f, s) in A.index else "--"

    def op(f, s, t, k):
        return f"{100 * O[k][f, s, t]:.0f}" if (f, s, t) in O.index else "--"

    row = lambda f, n, k: f"{n} & {k:,} & " + " & ".join(auc(f, s) for s in SPL) + r" \\"
    base = [
        ("power", "Band power"),
        ("age_sex", "Age and sex"),
        ("recording", "Recording length and amplitude"),
    ]
    w(
        "ladder",
        r"\begin{tabular}{@{}lrcccc@{}}\toprule Step & Encoder weights trained & IHBAS + MAX & IHBAS$\to$MAX & MAX$\to$IHBAS & Medicade \\ \midrule"
        + "\n"
        + "\n".join(row(*r) for r in STEPS)
        + "\n"
        + r"\midrule"
        + "\n"
        + "\n".join(row(*r) for r in CTRL)
        + "\n"
        + r"\midrule"
        + "\n"
        + "\n".join(f"{n} & & " + " & ".join(auc(f, s) for s in SPL) + r" \\" for f, n in base)
        + "\n"
        + r"\bottomrule\end{tabular}",
    )
    r2 = (
        lambda f, n: f"{n} & "
        + " & ".join(
            op(f, s, t, k) for s in ("cv", "external") for t in ("t", "t90") for k in ("sens", "spec")
        )
        + r" \\"
    )
    w(
        "operating",
        r"\begin{tabular}{@{}lcccccccc@{}}\toprule & \multicolumn{4}{c}{IHBAS + MAX} & \multicolumn{4}{c}{Medicade} \\ \cmidrule(lr){2-5}\cmidrule(l){6-9} & \multicolumn{2}{c}{Balanced} & \multicolumn{2}{c}{High sensitivity} & \multicolumn{2}{c}{Balanced} & \multicolumn{2}{c}{High sensitivity} \\ Step & Sens. & Spec. & Sens. & Spec. & Sens. & Spec. & Sens. & Spec. \\ \midrule"
        + "\n"
        + "\n".join(r2(f, n) for f, n, _ in STEPS)
        + "\n"
        + r"\midrule"
        + "\n"
        + "\n".join(r2(f, n) for f, n in base[:2])
        + "\n"
        + r"\bottomrule\end{tabular}",
    )


def cohort_table():
    p = patients(cohort())
    k = (
        pd.read_csv(REPO / "data/clinical.csv", keep_default_na=False)
        .set_index("pid")
        .reindex(p.pid)
        .reset_index()
    )
    C = []

    def frac(v, a="yes"):
        v = v[v != ""]
        return f"{(v == a).sum()}/{len(v)}" if len(v) else "--"

    for c in ("IHBAS", "MAX", "Medicade"):
        for y in (1, 0):
            m = ((p.center == c) & (p.y == y)).to_numpy()
            a = p.age[m].dropna()
            C.append(
                [
                    c if y else "",
                    "Epilepsy" if y else "Mimicker",
                    str(m.sum()),
                    f"{a.median():.0f} ({a.quantile(.25):.0f}--{a.quantile(.75):.0f})" if len(a) else "--",
                    frac(p.sex[m], "F"),
                    frac(k.naive[m]),
                    frac(k.ied[m]),
                    frac(k.report[m], "normal"),
                ]
            )
    w(
        "cohort",
        r"\begin{tabular}{@{}llrccccc@{}}\toprule Hospital & Group & Patients & Age, median (IQR) & Female & Drug-naive & Discharge seen & Normal report \\ \midrule"
        + "\n"
        + "\n".join(" & ".join(r) + r" \\" for r in C)
        + "\n"
        + r"\bottomrule\end{tabular}",
    )
    print("\n".join(" | ".join(r) for r in C))


def step_figure():
    A = pd.read_csv(REPO / "results/auc.csv")
    A = A[A.labels == "strict"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    M = pd.concat(
        [
            A[A["split"].isin(["IHBAS>MAX", "MAX>IHBAS"])]
            .groupby("family")[["auc", "lo", "hi"]]
            .mean()
            .assign(split="x")
            .reset_index(),
            A,
        ]
    )
    for a, s, t in zip(
        ax, ("cv", "x", "external"), ("a  Same hospitals", "b  Other hospital", "c  Medicade")
    ):
        g = M[M["split"] == s].set_index("family").reindex([f for f, *_ in STEPS]).reset_index()
        fg.forest(a, g, [n for _, n, _ in STEPS], t, s == "cv")
        for i, v in enumerate(g.auc):
            a.texts[i].set_text("--" if np.isnan(v) else f"{v:.2f}")
    fig.tight_layout(w_pad=1.6)
    [fig.savefig(REPO / f"figures/steps.{e}", dpi=170) for e in ("pdf", "png")]
    plt.close(fig)


def curves():
    F = sorted((REPO / "results").glob("ft_tuh_distill_r*.csv"))
    if not F:
        return
    R = pd.concat(map(pd.read_csv, F))
    R["mode"] = R.model.str.split(":").str[1]
    R = R[(R.split == "cv")]
    E = [
        (m, int(e), cauc(h.y.to_numpy(), h.p.to_numpy(), h.center.to_numpy()))
        for (m, _, e), h in R.groupby(["mode", "model", "epoch"])
    ]
    E = pd.DataFrame(E, columns=["mode", "epoch", "auc"])
    E.groupby(["mode", "epoch"]).auc.agg(["mean", "min", "max", "count"]).to_csv(REPO / "results/curves.csv")
    print(E.groupby(["mode", "epoch"]).auc.mean().unstack().round(3))


if __name__ == "__main__":
    cohort_table()
    ladder()
    step_figure()
    curves()


def curve_figure():
    """a: AUC during training, per level. b: frozen classifier against training patients, repeated random subsets."""
    R = pd.read_csv(REPO / "results/curves.csv").set_index("mode")
    Q = pd.read_csv(REPO / "results/learning_curve.csv")
    Q = Q[Q.C == "inner"].groupby(["family", "frac"]).auc.mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    st = dict(ms=6, lw=2, mec="white", mew=1)
    for m, n, c, k in (
        ("head", "Head only", "#898781", "o"),
        ("last1", "Last block", "#eb6834", "s"),
        ("clinic", "Full", "#2a78d6", "D"),
    ):
        g = R.loc[[m]].sort_values("epoch")
        ax[0].plot(g.epoch, g["mean"], color=c, marker=k, label=n, **st)
    for m, n, c, k in (
        ("tuh_distill", "Pretrained", "#2a78d6", "D"),
        ("power", "Band power", "#898781", "o"),
        ("random", "Untrained", "#eb6834", "s"),
    ):
        ax[1].plot(
            [25, 50, 75, 100], [Q[m, f] for f in (0.25, 0.5, 0.75, 1.0)], color=c, marker=k, label=n, **st
        )
    ax[0].set(xlabel="Epochs of fine-tuning", ylabel="AUC", xticks=[0, 5, 10, 20])
    ax[0].set_title("a  During fine-tuning", loc="left", fontweight="bold", fontsize=9)
    ax[1].set(xlabel="Training patients used (%)", xticks=[25, 50, 75, 100])
    ax[1].set_title("b  Frozen, with fewer patients", loc="left", fontweight="bold", fontsize=9)
    for a in ax:
        a.set_ylim(0.6, 0.74)
        a.grid(axis="y", color="#e1e0d9", lw=0.8)
        a.set_axisbelow(True)
        [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
        a.tick_params(length=0, labelsize=8)
        a.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(w_pad=2)
    [fig.savefig(REPO / f"figures/curves.{e}", dpi=170) for e in ("pdf", "png")]
    plt.close(fig)


if __name__ == "__main__":
    curve_figure()
