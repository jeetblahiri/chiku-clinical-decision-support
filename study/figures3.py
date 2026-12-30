"""Decision-support and brain-signal figures. python figures3.py -> figures/decision_support.png|pdf, figures/brain_by_type.png|pdf"""

from decision import *
from brain_types import CH, FE
from figures import BL, OR, GR, INK, MUT, plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from scipy.interpolate import RBFInterpolator

OUT_ = REPO / "figures"
clean = lambda a, t: (
    a.set_title(t, loc="left", fontsize=9.5, color=INK, fontweight="bold"),
    a.tick_params(length=0),
    [a.spines[s].set_visible(False) for s in ("top", "right", "left")],
)


def save(f, n):
    f.savefig(OUT_ / f"{n}.pdf", bbox_inches="tight")
    f.savefig(OUT_ / f"{n}.png", dpi=180, bbox_inches="tight")
    plt.close(f)


def support():
    R, W, _ = pickle.load(open(REPO / "data/private/decision.pkl", "rb"))
    M, _ = pickle.load(open(REPO / "data/private/decision_min.pkl", "rb"))
    f = plt.figure(figsize=(14.5, 4.1), layout="none")
    gs = f.add_gridspec(1, 3, left=0.14, right=0.99, width_ratios=(1, 1.05, 1), wspace=0.62)
    ax = [f.add_subplot(gs[i]) for i in range(3)]
    v = lambda X, k: [bt(X, k, h).mean(0) for h in "01"]
    a = ax[0]
    N = (
        ("Chiku 10 s", "Chiku, 10 s"),
        ("Chiku + panel", "Chiku + panel"),
        ("questions", "Questions only"),
        ("questions + Chiku 10 s", "Questions + Chiku, 10 s"),
        ("questions + Chiku + panel", "Questions + Chiku + panel"),
    )
    for i, (k, n) in enumerate(N[::-1]):
        b = v(R, k)
        m = (b[0] + b[1]) / 2
        lo, hi = np.quantile(m[1:], [0.025, 0.975])
        col = BL if "+ Chiku" in n else MUT
        a.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
        a.plot(m[0], i, "o", ms=9, color=col, mec="white", mew=1.5)
        a.text(hi + 0.006, i, f"{m[0]:.3f}", va="center", color=INK, fontsize=9)
    a.set_yticks(range(5), [n for _, n in N[::-1]], fontsize=9)
    a.set_xlim(0.65, 0.92)
    a.axvline(0.85, color="#cccccc", lw=1, zorder=0)
    a.text(0.85, 4.55, "0.85", ha="center", fontsize=8, color=MUT)
    a.set_ylim(-0.5, 4.8)
    a.set_xlabel("AUC, mean of the two hospitals (95% interval)")
    clean(a, "a  Questions and EEG together")
    a = ax[1]
    for kind, col, n in (
        ("full", BL, "with Chiku + panel"),
        ("10 s", OR, "with 10 s of EEG"),
        ("none", MUT, "questions only"),
    ):
        ks = range(0 if kind != "none" else 1, 13)
        z = [sum(b[0] for b in v(M, (kind, k))) / 2 for k in ks]
        a.plot(ks, z, color=col, lw=2, marker="o", ms=5, mec="white", mew=0.8, label=n)
    a.set_xlabel("number of questions, chosen in training patients")
    a.set_ylabel("AUC")
    a.set_ylim(0.68, 0.88)
    a.set_xticks(range(0, 13, 2))
    a.grid(axis="y", color="#eeeeee")
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    clean(a, "b  How many questions are needed")
    a = ax[2]
    w = np.array(W["q"]).mean(0)
    o = np.argsort(-np.abs(w))[:14]
    o = o[np.argsort(w[o])]
    a.barh(range(14), w[o], color=[OR if t > 0 else BL for t in w[o]], height=0.62)
    a.set_yticks(
        range(14),
        [
            QN[i]
            .replace("female", "female sex")
            .replace("age now", "older now")
            .replace("age at first", "older at first")
            .replace("years since", "longer since")
            for i in o
        ],
        fontsize=8.5,
    )
    a.axvline(0, color="#999999", lw=0.8)
    a.set_xlabel("← mimicker      weight      epilepsy →")
    clean(a, "c  What the answers say")
    save(f, "decision_support")


XY = dict(
    Fp1=(-0.31, 0.95),
    Fp2=(0.31, 0.95),
    F7=(-0.81, 0.59),
    F3=(-0.42, 0.52),
    Fz=(0, 0.5),
    F4=(0.42, 0.52),
    F8=(0.81, 0.59),
    T7=(-1, 0),
    C3=(-0.5, 0),
    Cz=(0, 0),
    C4=(0.5, 0),
    T8=(1, 0),
    P7=(-0.81, -0.59),
    P3=(-0.42, -0.52),
    Pz=(0, -0.5),
    P4=(0.42, -0.52),
    P8=(0.81, -0.59),
    O1=(-0.31, -0.95),
    O2=(0.31, -0.95),
)


def brain():
    D_, q, n = pickle.load(open(REPO / "data/private/brain.pkl", "rb"))
    K_ = list(D_)
    rows = [k for k in K_ if k.endswith("v all mimickers") and "All" not in k]
    rows = ["All epilepsy v all mimickers", "  drug-free only"] + rows
    U = ("total power", "theta", "beta", "main rhythm frequency", "theta synchrony")
    cm = LinearSegmentedColormap.from_list("d", [BL, "#f1f1ee", OR])
    P = np.array([XY[k] for k in CH]) * 0.86
    g = np.linspace(-1, 1, 90)
    gx, gy = np.meshgrid(g, g)
    ins = gx**2 + gy**2 <= 1
    f, ax = plt.subplots(len(rows), len(U), figsize=(9.6, 11))
    lab = {
        "All epilepsy v all mimickers": "All epilepsy",
        "  drug-free only": "Drug-free\npatients only",
        "Generalised tonic-clonic v all mimickers": "Generalised\ntonic-clonic",
        "Myoclonic (JME) v all mimickers": "Myoclonic\n(JME)",
        "Focal, left v all mimickers": "Focal, left",
        "Focal, right v all mimickers": "Focal, right",
    }
    for i, r in enumerate(rows):
        for j, u in enumerate(U):
            a = ax[i, j]
            t = FE.index(u)
            e = D_[r][0][t]
            s = q[K_.index(r), t] < 0.05
            z = np.full(gx.shape, np.nan)
            z[ins] = RBFInterpolator(P, e, smoothing=0.02, kernel="thin_plate_spline")(
                np.c_[gx[ins], gy[ins]]
            )
            im = a.contourf(gx, gy, z, levels=np.linspace(-0.8, 0.8, 17), cmap=cm, extend="both")
            a.add_patch(Circle((0, 0), 1, fill=False, color="#777777", lw=1))
            a.plot([-0.1, 0, 0.1], [0.995, 1.12, 0.995], color="#777777", lw=1)
            a.scatter(*P[s].T, s=11, color=INK, zorder=3)
            a.scatter(*P[~s].T, s=7, facecolor="none", edgecolor="#888888", lw=0.6, zorder=3)
            a.set_aspect("equal")
            a.set_xlim(-1.08, 1.08)
            a.set_ylim(-1.08, 1.18)
            a.axis("off")
            if i == 0:
                a.set_title(
                    {
                        "total power": "Signal strength",
                        "theta": "Theta share\n(4–8 Hz)",
                        "beta": "Beta share\n(13–30 Hz)",
                        "main rhythm frequency": "Main rhythm\nfrequency",
                        "theta synchrony": "Theta\nsynchrony",
                    }[u],
                    fontsize=9.5,
                    color=INK,
                    pad=8,
                )
        k = n[r]
        ax[i, 0].text(-1.25, 0, f"{lab[r]}\n{k[0]} v {k[1]}", ha="right", va="center", fontsize=9, color=INK)
    cb = f.colorbar(im, ax=ax, shrink=0.32, pad=0.02, ticks=[-0.8, -0.4, 0, 0.4, 0.8])
    cb.set_label("epilepsy minus mimickers (SD), age, sex and hospital removed", fontsize=8.5)
    cb.outline.set_visible(False)
    f.text(
        0.5,
        0.075,
        "Filled dots: difference holds after correction for all comparisons (false discovery rate 0.05). Front of the head is up.",
        ha="center",
        fontsize=8.5,
        color=MUT,
    )
    save(f, "brain_by_type")


if __name__ == "__main__":
    support()
    brain()
