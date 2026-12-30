"""Choice of the final model on the 801 development patients. Same helper is used when the lock is opened."""

from drug_report import *

MEAN = [(f"tuh_distill_r{i}", "mean3") for i in range(3)]
BG = [(f"tuh_distill_r{i}", k) for i in range(3) for k in STAT]
SM, BP = [("raw", "SME")], [("raw", "band power")]
LIST = {
    "Chiku mean + SME": (MEAN, SM),
    "Chiku-background + SME": (BG, SM),
    "Chiku-background + band power": (BG, BP),
    "Chiku-background + SME + band power": (BG, SM, BP),
}


def fuse(P, blocks, z):
    """P: key -> score vector; every block is the mean of its standardised members, blocks are standardised again and summed"""
    return sum(z(np.mean([z(P[k]) for k in b], 0)) for b in blocks)


if __name__ == "__main__":
    d = pd.read_csv(REPO / "data/drugs.csv", keep_default_na=False)
    c = d.center.to_numpy()
    P = {}
    for f in ("main", "rest"):
        P |= pickle.load(open(REPO / f"results/drug_{f}.pkl", "rb"))[1]
    G = list(groups_(d).items())[:2]
    B = boot(d, 300)
    for n, bl in LIST.items():
        S = np.stack(
            [fuse({k: P["T1", k][r] for b in bl for k in b}, bl, lambda p: zs(p, c)) for r in range(5)]
        )
        v = [np.mean(auc(d, S, k)) for _, k in G]
        ci = [np.quantile([np.mean(auc(d, S[:2], k, i)) for i in B], [0.025, 0.975]).round(3) for _, k in G]
        print(f"{n:38} A {v[0]:.4f} {ci[0]} B {v[1]:.4f} {ci[1]} average {np.mean(v):.4f}")
