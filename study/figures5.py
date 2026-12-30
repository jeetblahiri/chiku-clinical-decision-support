"""Figures of the final paper. python figures5.py -> figures/*.pdf|png"""

from figures3 import *
import figures3, os, re as re_
from matplotlib.lines import Line2D

figures3.OUT_ = REPO / "figures"
V2 = REPO / "results"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
    }
)
W = 7.1


def dot(a, x, lo, hi, i, col, txt=None, ms=6.5, **k):
    a.plot([lo, hi], [i, i], color=col, lw=1.6, solid_capstyle="round")
    a.plot(x, i, "o", ms=ms, color=col, mec="white", mew=1, **k)
    if txt:
        a.text(hi + 0.006, i, txt, va="center", fontsize=7.5, color=INK)


def accuracy():
    B = pickle.load(open(REPO / "data/private/paper_boot.pkl", "rb"))
    f = plt.figure(figsize=(W, 3.1), layout="none")
    gs = f.add_gridspec(
        1, 3, left=0.17, right=0.995, bottom=0.19, top=0.86, width_ratios=(1.25, 0.9, 0.85), wspace=0.42
    )
    ax = [f.add_subplot(gs[i]) for i in range(3)]
    C3 = (
        ("tool, whole recording", BL, "answers + whole EEG"),
        ("tool, 10 s", OR, "answers + 10 s of EEG"),
        ("8 answers only", MUT, "answers only"),
    )
    a = ax[0]
    G = (
        ("all patients", "All patients"),
        ("all 8 answered", "All eight\nanswered"),
        ("drug-free both", "Drug-free"),
        ("epilepsy WITH reported discharges v all mimickers", "Discharges\nreported"),
        ("epilepsy WITHOUT reported discharges v all mimickers", "No discharges\nreported"),
    )
    for i, (k, _) in enumerate(G[::-1]):
        for s, (n, col, l) in zip((0.25, 0, -0.25), C3):
            m = B[k][n].mean(1)
            dot(a, m[0], *np.percentile(m[1:], (2.5, 97.5)), i + s, col, ms=5.5, label=l if i == 0 else None)
    a.set_yticks(range(5), [n for _, n in G[::-1]])
    a.set_xlabel("AUC, mean of the two hospitals")
    a.set_xlim(0.72, 0.94)
    a.set_ylim(-0.55, 5.55)
    a.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.02),
        fontsize=6.8,
        labelspacing=0.2,
        handletextpad=0.2,
    )
    clean(a, "a  Accuracy by patient group")
    a = ax[1]
    T = pd.read_csv(V2 / "clinic_coverage.csv")
    for n, col in (
        ("8 questions + Chiku + panel", BL),
        ("8 questions + Chiku 10 s", OR),
        ("8 questions", MUT),
    ):
        t = T[T.tool == n]
        a.plot(
            100 * t.target,
            (t.auc_IHBAS + t.auc_MAX) / 2,
            color=col,
            lw=1.6,
            marker="o",
            ms=4.5,
            mec="white",
            mew=0.8,
        )
    a.invert_xaxis()
    a.set_xlabel("patients answered (%), clearest first")
    a.set_ylabel("AUC among those answered")
    a.grid(axis="y", color="#eeeeee")
    a.set_axisbelow(True)
    a.set_ylim(0.8, 0.93)
    clean(a, "b  Withholding")
    a = ax[2]
    z = np.load(REPO / "data/private/prototype_cv.npz")["full_p"]
    ed = (0, 0.3, 0.5, 0.7, 0.85, 0.95, 1.001)
    g = np.random.default_rng(0)
    kk = np.flatnonzero(K)
    a.plot([0, 100], [0, 100], color="#cccccc", lw=1, zorder=0)
    mid = []
    for lo, hi in zip(ed, ed[1:]):

        def v(i):
            m = (z[:, i] >= lo) & (z[:, i] < hi)
            return 100 * z[:, i][m].mean(), 100 * np.tile(y[i], (5, 1))[m].mean()

        x, w = v(kk)
        b = np.percentile([v(g.choice(kk, len(kk)))[1] for _ in range(300)], (2.5, 97.5))
        mid.append((x, w))
        a.plot([x, x], b, color=BL, lw=1.6, solid_capstyle="round")
        a.plot(x, w, "o", ms=6, color=BL, mec="white", mew=1)
    a.set_xlabel("chance stated (%)")
    a.set_ylabel("epilepsy found (%)")
    a.set_xlim(0, 102)
    a.set_ylim(0, 102)
    clean(a, "c  Stated and found")
    print("calibration", np.round(mid))
    save(f, "accuracy")


def head(a, e, lim, cm):
    P = np.array([XY[k] for k in CH]) * 0.86
    g = np.linspace(-1, 1, 120)
    gx, gy = np.meshgrid(g, g)
    ins = gx**2 + gy**2 <= 1
    z = np.full(gx.shape, np.nan)
    z[ins] = RBFInterpolator(P, e, smoothing=0.02, kernel="thin_plate_spline")(np.c_[gx[ins], gy[ins]])
    im = a.contourf(gx, gy, z, levels=np.linspace(*lim, 13), cmap=cm, extend="both")
    a.add_patch(Circle((0, 0), 1, fill=False, color="#777777", lw=1))
    a.plot([-0.1, 0, 0.1], [0.995, 1.12, 0.995], color="#777777", lw=1)
    a.scatter(*P.T, s=5, color=INK, zorder=3)
    a.set_aspect("equal")
    a.set_xlim(-1.1, 1.1)
    a.set_ylim(-1.1, 1.2)
    a.axis("off")
    return im, P


def learned():
    D = pd.read_csv(V2 / "learned.csv").set_index("what")
    T = pd.read_csv(V2 / "perturb.csv").set_index("change")
    H = pd.read_csv(V2 / "sites.csv")
    f = plt.figure(figsize=(W, 5.5), layout="none")
    gt = f.add_gridspec(
        1, 2, left=0.19, right=0.985, bottom=0.585, top=0.95, width_ratios=(1.25, 0.8), wspace=0.18
    )
    gb = f.add_gridspec(
        1, 2, left=0.12, right=0.985, bottom=0.09, top=0.44, width_ratios=(0.72, 1), wspace=0.95
    )
    a = f.add_subplot(gt[0])
    N = [
        "signal power",
        "beta share",
        "slowing",
        "main rhythm frequency",
        "alpha share",
        "theta share",
        "age",
        "theta synchrony",
        "alpha synchrony",
        "steadiness over time",
    ]
    for i, n in enumerate(N[::-1]):
        r = D.loc[n]
        dot(
            a,
            r.untrained,
            max(r.ulo, -0.05),
            r.uhi,
            i - 0.17,
            MUT,
            ms=5,
            label="same network, untrained" if i == 0 else None,
        )
        dot(a, r.pretrained, r.lo, r.hi, i + 0.17, BL, ms=5.5, label="pretrained" if i == 0 else None)
    a.set_yticks(range(len(N)), [{"age": "patient's age"}.get(n, n) for n in N[::-1]])
    a.set_xlim(-0.06, 1.01)
    a.set_xlabel("share of the variation read from the frozen features (R²)")
    h, l = a.get_legend_handles_labels()
    a.legend(h[::-1], l[::-1], frameon=False, loc="upper left", bbox_to_anchor=(0, 0.98))
    clean(a, "a  What the features contain")
    a = f.add_subplot(gt[1])
    im, P = head(a, H.percent.values, (0, 10), LinearSegmentedColormap.from_list("s", ["#f6f7fa", BL]))
    [
        a.text(p[0], p[1] - 0.13, s, ha="center", fontsize=5.8, color="white" if v > 8 else INK)
        for p, s, v in zip(P, CH, H.percent)
    ]
    a.set_title("b  Where the evidence lies", loc="left", fontsize=9.5, color=INK, fontweight="bold", x=-0.18)
    cb = f.colorbar(im, ax=a, shrink=0.62, pad=0.03, ticks=(0, 5, 10))
    cb.outline.set_visible(False)
    cb.set_label("share of the evidence (%)", fontsize=7.5)
    a = f.add_subplot(gb[0])
    B_ = ("delta", "theta", "alpha", "beta", "all")
    for i, b in enumerate(B_[::-1]):
        for g, col, s in (
            (".5" if b != "all" else ".8", BL, -0.17),
            ("1.5" if b != "all" else "1.25", OR, 0.17),
        ):
            v = T.loc[f"{b} x0{g}" if g[0] == "." else f"{b} x{g}", "shift"]
            a.barh(i + s, v, height=0.3, color=col)
    a.set_yticks(range(5), ["all, ×0.8 or ×1.25", "beta", "alpha", "theta", "delta"])
    a.axvline(0, color="#999999", lw=0.8)
    a.set_xlim(-1.1, 1.1)
    a.set_xlabel("← mimicker    change in score (SD)    epilepsy →")
    a.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=OR), plt.Rectangle((0, 0), 1, 1, color=BL)],
        labels=["×1.5", "×0.5"],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.04, 0.1),
        handlelength=1,
    )
    clean(a, "c  Which rhythm moves the score")
    a = f.add_subplot(gb[1])
    R = (
        ("as recorded", "as recorded", None),
        ("phases shifted, sites together", "all waveforms destroyed", "rhythms and links between sites kept"),
        ("phases shifted, sites apart", "links between sites destroyed too", "rhythms kept"),
        ("hide frontal", "frontal sites hidden", 0),
        ("hide temporal", "temporal sites hidden", 0),
        ("hide central", "central sites hidden", 0),
        ("hide parietal", "parietal sites hidden", 0),
        ("hide occipital", "occipital sites hidden", 0),
    )
    for i, (k, l, _) in enumerate(R[::-1]):
        r = T.loc[k]
        sig = r.dhi < 0
        dot(a, r.auc, r.lo, r.hi, i, INK if k == "as recorded" else OR if sig else BL, f"{r.auc:.2f}")
    a.set_yticks(range(len(R)), [l for _, l, _ in R[::-1]])
    a.set_xlim(0.62, 0.79)
    a.set_xticks((0.65, 0.7, 0.75))
    a.axvline(T.loc["as recorded", "auc"], color="#cccccc", lw=1, zorder=0)
    a.set_xlabel("AUC of Chiku alone")
    a.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=OR, mec="white", ms=6.5),
            Line2D([], [], marker="o", ls="", color=BL, mec="white", ms=6.5),
        ],
        labels=["accuracy lost", "no clear loss"],
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.75, -0.32),
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.1,
    )
    clean(a, "d  What the decision needs")
    save(f, "learned")


def external():
    L = [l.strip() for l in open(V2 / "holdout.txt")]
    i0, i1 = [next(j for j, l in enumerate(L) if l.startswith(s)) for s in ("PRIMARY SET", "SHORTCUTS")]
    g = lambda ls: {
        m[1].strip(): tuple(map(float, m.groups()[1:]))
        for l in ls
        if (m := re_.match(r"(.+?)\s+([\d.]+) \[([\d.]+), ([\d.]+)\]", l))
    }
    A, S_ = g(L[i0 + 1 : i0 + 6]), g(L[i1 + 1 : i1 + 8])
    M = {
        k: v
        for k, v in g(
            [l.replace("pairs of similar ", "") for l in L if l.startswith("pairs of similar")]
        ).items()
    }
    f = plt.figure(figsize=(W, 2.75), layout="none")
    gs = f.add_gridspec(
        1, 2, left=0.2, right=0.97, bottom=0.17, top=0.88, width_ratios=(1, 0.85), wspace=0.62
    )
    a = f.add_subplot(gs[0])
    R = [
        ("EEG, full", "System's EEG part, whole", BL),
        ("EEG, quick", "System's EEG part, 10 s", BL),
        ("Chiku alone", "Chiku alone", BL),
        ("day", "Recording date", OR),
        ("power", "Signal strength", OR),
        ("length", "Recording length", OR),
    ]
    for i, (k, l, col) in enumerate(R[::-1]):
        v = (A | S_)[k]
        dot(a, *v, i, col, f"{v[0]:.2f}")
    a.set_yticks(range(len(R)), [l for _, l, _ in R[::-1]])
    a.axvline(0.5, color="#999999", lw=0.8)
    a.set_xlim(0.42, 0.97)
    a.set_xlabel("AUC in Medicade")
    a.axhline(2.5, color="#dddddd", lw=0.8)
    clean(a, "a  The system and simple shortcuts")
    a = f.add_subplot(gs[1])
    Q_ = [
        ("EEG, full", None, "all patients"),
        ("length", "EEG, full", "similar length"),
        ("power", "EEG, full", "similar strength"),
        ("day", "EEG, full", "similar date"),
    ]
    for i, (k, s, l) in enumerate(Q_[::-1]):
        v = (
            A[k]
            if s is None
            else next(x for n, x in M.items() if n.split()[0] == k and n.endswith("EEG, full"))
        )
        dot(a, *v, i, BL if v[1] > 0.5 else MUT, f"{v[0]:.2f}")
    a.set_yticks(range(4), [l for *_, l in Q_[::-1]])
    a.axvline(0.5, color="#999999", lw=0.8)
    a.set_xlim(0.42, 0.97)
    a.set_ylim(-0.5, 3.5)
    a.set_xlabel("AUC of the EEG part, whole recording")
    clean(a, "b  Comparing like with like")
    save(f, "external")


def brain5():
    D_, q, n = pickle.load(open(REPO / "data/private/brain.pkl", "rb"))
    K_ = list(D_)
    rows = (
        ("All epilepsy v all mimickers", "All epilepsy"),
        ("  drug-free only", "Drug-free only"),
        ("  epilepsy without discharges", "No discharges\nreported"),
        ("Generalised tonic-clonic v all mimickers", "Generalised\ntonic-clonic"),
        ("Myoclonic (JME) v all mimickers", "Myoclonic\n(JME)"),
        ("Focal, left v all mimickers", "Focal, left"),
        ("Focal, right v all mimickers", "Focal, right"),
    )
    U = (
        ("total power", "Signal\nstrength"),
        ("theta", "Theta\nshare"),
        ("beta", "Beta\nshare"),
        ("main rhythm frequency", "Main rhythm\nfrequency"),
        ("theta synchrony", "Theta\nsynchrony"),
    )
    cm = LinearSegmentedColormap.from_list("d", [BL, "#f1f1ee", OR])
    f, ax = plt.subplots(len(rows), 5, figsize=(6, 7.3), layout="none")
    f.subplots_adjust(left=0.17, right=0.87, top=0.94, bottom=0.02, wspace=0.05, hspace=0.05)
    for i, (r, l) in enumerate(rows):
        for j, (u, t) in enumerate(U):
            a = ax[i, j]
            k = FE.index(u)
            im, P = head(a, D_[r][0][k], (-0.8, 0.8), cm)
            [z.remove() for z in a.collections[1:]]
            s = q[K_.index(r), k] < 0.05
            a.scatter(*P[s].T, s=7, color=INK, zorder=3)
            a.scatter(*P[~s].T, s=4.5, facecolor="none", edgecolor="#888888", lw=0.5, zorder=3)
            if i == 0:
                a.set_title(t, fontsize=8, color=INK, pad=4)
        ax[i, 0].text(
            -1.25, 0, f"{l}\n{n[r][0]} v {n[r][1]}", ha="right", va="center", fontsize=7.5, color=INK
        )
    c_ = f.add_axes([0.9, 0.35, 0.018, 0.3])
    cb = f.colorbar(im, cax=c_, ticks=[-0.8, -0.4, 0, 0.4, 0.8])
    cb.set_label("epilepsy minus mimickers (SD)", fontsize=7.5)
    cb.outline.set_visible(False)
    save(f, "brain")


if __name__ == "__main__":
    import sys

    for n in sys.argv[1:] or ("accuracy", "learned", "external"):
        globals()[n]()
