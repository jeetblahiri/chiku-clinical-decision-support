"""Fine-tuning the 2.5M Chiku, for the paper's appendix. python tuning_table.py -> tables/tuning.tex, results/tuning.txt"""

import pickle, numpy as np
from site_eval import load, bt, K, REPO

X = load()
R = pickle.load(open(REPO / "data/private/decision_trees.pkl", "rb"))
X |= {
    ("tool", k, "both"): R[n]
    for k, n in (
        ("frozen", "linear: + frozen Chiku + panel (same scaling)"),
        ("tuned", "linear: + fine-tuned Chiku + panel"),
    )
}
m3 = lambda k: np.stack([bt(X, k, "0").mean(0), bt(X, k, "1").mean(0)])
q = lambda v: np.percentile(v[1:], (2.5, 97.5))
tx = lambda x: f"{x:.3f}".replace("-", "$-$")
sg = lambda x: ("+" if x >= 0 else "$-$") + f"{abs(x):.3f}"
ci = lambda v: f"{v[0]:.3f} ({q(v)[0]:.3f}--{q(v)[1]:.3f})"
rows, log = [], []


def block(title, ref, items):
    b = m3(ref)
    rows.append(("\\midrule " if rows else "") + f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
    for k, l in items:
        assert len(X[k]) == 5, (k, len(X[k]))
        u = m3(k)
        d = (u - b).mean(0)
        c = "Reference" if k == ref else f"{sg(d[0])} ({tx(q(d)[0])} to {tx(q(d)[1])})"
        up = int((((bt(X, k, "0") - bt(X, ref, "0")) + (bt(X, k, "1") - bt(X, ref, "1")))[:, 0] > 0).sum())
        rows.append(f"{l} & {ci(u[0])} & {ci(u[1])} & {u.mean(0)[0]:.3f} & {c} \\\\")
        log.append(
            f"{title:38} {l:62} {u[0][0]:.3f} {u[1][0]:.3f} {u.mean(0)[0]:.3f} {d[0]:+.4f} [{q(d)[0]:+.4f}, {q(d)[1]:+.4f}] higher in {up}/5"
        )


F = ("S0", "frozen", "joint")
block(
    "EEG alone",
    F,
    [
        (F, "Frozen, readout from both hospitals"),
        (("S0", "frozen", "own"), "Frozen, readout from the same hospital"),
        (("S0", "tuned", "joint"), "Fine-tuned on both hospitals"),
        (("S0", "tuned", "own"), "Fine-tuned on the same hospital"),
        (("S0", "tuned", "joint then own"), "Fine-tuned on both, then on the same hospital"),
        (("own archive", "frozen", "own"), "Pretraining continued in the same hospital, frozen"),
        (("own archive", "tuned", "own"), "Pretraining continued, then fine-tuned, same hospital"),
    ],
)
block(
    "All questions, Chiku and the panel",
    ("tool", "frozen", "both"),
    [(("tool", "frozen", "both"), "Frozen"), (("tool", "tuned", "both"), "Fine-tuned on both hospitals")],
)
(REPO / "tables/tuning.tex").write_text(
    "\\begin{tabular}{@{}lcccc@{}}\\toprule\nEncoder & IHBAS & MAX & Mean & Change from frozen \\\\\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\\end{tabular}\n"
)
s = f"patients {K.sum()}, five partitions\n" + "\n".join(log)
(REPO / "results/tuning.txt").write_text(s + "\n")
print(s)
