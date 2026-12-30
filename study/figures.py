"""Figures from results/*.csv. Direct labels on every mark; blue = Chiku, orange = same network untrained, grey = other."""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO

BL, OR, GR, INK, MUT = "#2a78d6", "#eb6834", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 8,
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": MUT,
        "xtick.color": MUT,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "pdf.fonttype": 42,
    }
)
NAME = {
    "tuh_distill": "Chiku, 122K (public data only)",
    "exposed_distill": "Chiku, 122K (hospital-exposed)",
    "tuh_direct": "Chiku, 122K (no teacher)",
    "tuh_M": "Chiku-M, 8.5M (public data only)",
    "random": "Same network, untrained",
    "power": "Band power",
    "analytic": "Band power + cross-spectra",
    "age_sex": "Age and sex",
    "recording": "Recording properties",
    "tuh_distill+age_sex": "Chiku, 122K + age and sex",
}
col = lambda f: BL if f.startswith("tuh_distill") else OR if f.startswith("random") else GR


def forest(ax, t, names, title, lab=True):
    for i, (_, r) in enumerate(t.iterrows()):
        c = col(r.family)
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(r.auc, i, "o", ms=7, color=c, mec="white", mew=1.2)
        ax.text(1.02, i, f"{r.auc:.2f}", transform=ax.get_yaxis_transform(), va="center", color=INK)
    ax.axvline(0.5, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlim(0.4, 0.9)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_yticks(range(len(t)), names if lab else [""] * len(t))
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#eeeeee", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xlabel("AUC (95% CI)")


def main():
    A = pd.read_csv(REPO / "results/auc.csv")
    A = A[A.labels == "strict"]
    order = [f for f in NAME if f in set(A.family)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=False)
    for a, s, t in zip(
        ax, ("cv", "external"), ("a  IHBAS and MAX, cross-validated", "b  Medicade, external")
    ):
        g = A[A.split == s].set_index("family").reindex(order).reset_index()
        forest(a, g, [NAME[f] for f in order], t, s == "cv")
        for i, v in enumerate(g.auc):
            if np.isnan(v):
                a.texts[i].set_text("n/a")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(REPO / "figures/models.pdf")
    fig.savefig(REPO / "figures/models.png", dpi=170)
    G = pd.read_csv(REPO / "results/subgroups.csv")
    L = {
        "all": "All patients",
        "drug_naive": "Drug-naive patients",
        "no_discharge": "No discharge seen",
        "no_discharge_normal_report": "No discharge, normal report",
        "psychogenic": "Epilepsy vs psychogenic",
        "syncope": "Epilepsy vs syncope/cardiac",
        "generalised": "Generalised epilepsy",
        "focal": "Focal epilepsy",
        "age_18_45": "Aged 18 to 45",
    }
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for a, f, t in zip(ax, ("tuh_distill", "power"), ("a  Chiku, 122K (public data only)", "b  Band power")):
        g = G[G.family == f].set_index("group").reindex(L).reset_index()
        g["family"] = f
        forest(
            a, g, [f"{L[r.group]} ({r.epi:.0f}/{r.mim:.0f})" for r in g.itertuples()], t, f == "tuh_distill"
        )
    fig.tight_layout(w_pad=2.5)
    fig.savefig(REPO / "figures/subgroups.pdf")
    fig.savefig(REPO / "figures/subgroups.png", dpi=170)


if __name__ == "__main__":
    main()
