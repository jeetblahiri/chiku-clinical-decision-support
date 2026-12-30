"""Tables of the final paper from the result files. python paper_tables.py -> tables/*.tex"""

import json, os, pickle, numpy as np, pandas as pd
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
T = REPO / "tables"
B = pickle.load(open(REPO / "data/private/paper_boot.pkl", "rb"))
C = json.load(open(REPO / "weights/decision_card.json"))
D = pd.read_csv(REPO / "results/ablate.csv")


def w(n, cols, head, rows):
    (T / f"{n}.tex").write_text(
        f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\\toprule\n{head} \\\\\\midrule\n"
        + "\n".join(r if r.startswith(("\\multi", "\\mid")) else r + " \\\\" for r in rows)
        + "\n\\bottomrule\\end{tabular}\n"
    )


ci = lambda v: f"{v[0]:.3f} ({np.percentile(v[1:], 2.5):.3f}--{np.percentile(v[1:], 97.5):.3f})"
sg = lambda x: f"{x:+.3f}".replace("-", "$-$").replace("+", "$+$")
lo_ = lambda x: f"{x:.3f}".replace("-", "$-$")


def dci(v):
    return f"{sg(v[0])} ({lo_(np.percentile(v[1:], 2.5))} to {lo_(np.percentile(v[1:], 97.5))})"


N = (
    ("8 answers only", "Eight answers alone"),
    ("Chiku alone, 10 s", "Chiku alone, ten seconds"),
    ("Chiku alone, whole", "Chiku alone, whole recording"),
    ("tool, 10 s", "\\textbf{System, ten seconds of EEG}"),
    ("tool, whole recording", "\\textbf{System, whole recording}"),
)
A = B["all patients"]
w(
    "main",
    "lccc",
    "Information used & IHBAS & MAX & Mean of both",
    [f"{l} & {ci(A[k][:, 0])} & {ci(A[k][:, 1])} & {ci(A[k].mean(1))}" for k, l in N],
)
G = (
    ("all patients", "All patients"),
    ("all 8 answered", "All eight questions answered"),
    ("drug-free both", "Drug-free patients in both groups"),
    ("epilepsy WITH reported discharges v all mimickers", "Epilepsy with reported discharges"),
    ("epilepsy WITHOUT reported discharges v all mimickers", "Epilepsy without reported discharges"),
)
nn = {
    "all patients": (822, 236),
    "all 8 answered": (601, 159),
    "drug-free both": (205, 140),
    G[3][0]: (203, 236),
    G[4][0]: (293, 236),
}
w(
    "groups",
    "lcccc",
    "Group & Epilepsy / mimickers & Eight answers & System, whole recording & Gain from EEG",
    [
        f"{l} & {nn[k][0]} / {nn[k][1]} & {ci(B[k]['8 answers only'].mean(1))} & {ci(B[k]['tool, whole recording'].mean(1))} & {dci((B[k]['tool, whole recording'] - B[k]['8 answers only']).mean(1))}"
        for k, l in G
    ],
)
R = []
for a, t in (("full", "Whole recording"), ("quick", "Ten seconds")):
    for h in ("IHBAS", "MAX"):
        q = C["arms"][a][h]
        e, u, m = q["epilepsy"], q["unclear"], q["away"]
        se = e["share"] * e["epilepsy"] / (e["share"] * e["epilepsy"] + m["share"] * m["epilepsy"])
        sp = (
            m["share"]
            * (1 - m["epilepsy"])
            / (m["share"] * (1 - m["epilepsy"]) + e["share"] * (1 - e["epilepsy"]))
        )
        R.append(
            f"{t if h == 'IHBAS' else ''} & {h} & "
            + " & ".join(f"{100 * v['share']:.0f} & {100 * v['epilepsy']:.0f}" for v in (e, u, m))
            + f" & {100 * se:.0f} & {100 * sp:.0f}"
        )
w(
    "outcomes",
    "llrrrrrrrr",
    "& & \\multicolumn{2}{c}{Points towards} & \\multicolumn{2}{c}{Unclear} & \\multicolumn{2}{c}{Points away} & \\multicolumn{2}{c}{When answered} \\\\ \\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-10} EEG used & Hospital & Patients & Epilepsy & Patients & Epilepsy & Patients & Epilepsy & Sens. & Spec.",
    R,
)
g = lambda k, wh: D[(D.kind == k) & (D.what == wh)].iloc[0]
f_ = lambda r: f"{r['mean']:.3f} & {sg(r.change)} ({lo_(r.lo)} to {lo_(r.hi)})"
base = g("full", "all questions + all EEG")
J = []
J += ["\\multicolumn{3}{@{}l}{\\emph{Eight questions, one left out}} \\\\"]
Q8 = (
    ("years since first episode", "Time since first episode"),
    ("mood or behaviour", "Mood or behaviour"),
    ("age now", "Age"),
    ("breath, heart or sweating", "Breath, heart or sweating"),
    ("pain, numbness or weakness", "Pain, numbness or weakness"),
    ("female", "Sex"),
    ("froths at the mouth", "Froth at the mouth"),
    ("bites tongue", "Tongue bite"),
)
J += [f"{l} & {f_(g('8-question form without', q))}" for q, l in Q8]
J += ["\\midrule \\multicolumn{3}{@{}l}{\\emph{All questions, one EEG description added}} \\\\"]
EE = (
    ("panel", "Background panel"),
    ("Chiku 122K", "Chiku, 122 thousand parameters"),
    ("Chiku 2.5M", "Chiku, 2.5 million parameters"),
    ("band power", "Band power"),
    ("SME", "SME"),
)
J += [f"{l} & {f_(g('questions + one EEG part', q))}" for q, l in EE]
J += ["\\midrule \\multicolumn{3}{@{}l}{\\emph{EEG description on its own}} \\\\"] + [
    f"{l} & {f_(g('EEG part alone', q))}" for q, l in EE
]
J += ["\\midrule \\multicolumn{3}{@{}l}{\\emph{Everything, with one EEG source left out}} \\\\"] + [
    f"{l} & {f_(g('remove EEG part', q))}"
    for q, l in (("panel", "Background panel"), ("every Chiku", "Every Chiku model"))
]
w("ablation", "lcc", "Model & AUC & Change from the reference", J)
print(open(T / "ablation.tex").read())
print(
    "reference",
    base["mean"],
    D[D.kind == "8-question form without"].iloc[0][["mean", "change"]].tolist(),
    D[(D.kind == "full")][["what", "mean"]].to_string(),
)
w(
    "cohort3",
    "llrlrrrr",
    "Site & Group & Patients & Age, median (IQR) & Female & Drug-free & Discharges & All answered",
    [
        "IHBAS & Epilepsy & 541 & 22 (18--32) & 228/538 & 129 & 124/290 & 441",
        " & Mimicker & 112 & 24 (17--34) & 76/107 & 84 & 1/64 & 75",
        "MAX & Epilepsy & 281 & 26 (19--37) & 123/280 & 76 & 79/206 & 160",
        " & Mimicker & 124 & 40 (29--53) & 71/124 & 56 & 3/109 & 84",
    ],
)
PB = pd.read_csv(REPO / "results/published.csv").set_index(["kind", "model"])
PM = (
    ("chiku mean", "Chiku, average output", "0.12"),
    ("chiku", "Chiku, readout of the system", "0.12"),
    ("chiku 2.5M", "Larger Chiku, average output", "2.5"),
    ("pratibha2", "PRATIBHA-2~\\citep{kulkarni2026manas2}", "92.8"),
    ("axon", "AXON~\\citep{jain2026axon}", "118.6"),
    ("eegpt", "EEGPT~\\citep{wang2024eegpt}", "25.3"),
    ("labram", "LaBraM~\\citep{jiang2024labram}", "5.8"),
    ("reve", "REVE~\\citep{elouahidi2025reve}", "69.2"),
    ("codebrain", "CodeBrain~\\citep{ma2026codebrain}", "15.2"),
    ("cbramod", "CBraMod~\\citep{wang2025cbramod}", "4.9"),
    ("eegdino", "EEG-DINO~\\citep{wang2025eegdino}", "4.4"),
    ("luna", "LUNA~\\citep{doner2025luna}", "6.6"),
    ("biot", "BIOT~\\citep{yang2023biot}", "3.2"),
)


def pc(k, m):
    r = PB.loc[(k, m)]
    return f"{r['mean']:.3f} ({r.lo:.3f}--{r.hi:.3f}) & " + (
        "Reference"
        if m == "chiku mean"
        else f"{sg(-r['chiku mean minus'])} ({lo_(-r['chiku mean hi'])} to {lo_(-r['chiku mean lo'])})"
    )


PR = [f"{l} & {n} & {pc('eeg', m)} & {pc('with', m)}" for m, l, n in PM]
PR.insert(3, "\\midrule")
w(
    "published",
    "lrcccc",
    " & Parameters & \\multicolumn{2}{c}{EEG alone} & \\multicolumn{2}{c}{With the eight answers} \\\\ \\cmidrule(lr){3-4}\\cmidrule(l){5-6} Model & (millions) & AUC & Difference & AUC & Difference",
    PR,
)
for n in ("main", "groups", "outcomes", "published"):
    print(open(T / f"{n}.tex").read())
