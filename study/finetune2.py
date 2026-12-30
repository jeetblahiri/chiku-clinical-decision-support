"""Recipe v2. python finetune2.py study|union REPEAT ENCODER [MODE...]   modes: last1 clinic; epoch 0 = frozen
Saves held-out scores at epochs 0, 5, 10; the last epoch is the result."""

import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO, balance, cauc
from encoders import load
from finetune import DEV, NWIN, PER, BS, WarmHead, augment, groups, make, rank_loss

EPOCHS, LR_HEAD, LR_ENC, MARKS, CS = 10, 2e-5, 1e-4, (0, 5, 10), (1e-4, 1e-3, 1e-2)


def cohort2(which):
    """-> one row per patient: pid center y study recs"""
    if which == "union":
        d = pd.read_csv(REPO / "data/union.csv", keep_default_na=False)
        src = d.rec
    else:
        import hashlib
        from sme_embed import recordings
        from cohort import patient

        d = recordings()
        d["rec"] = d.path.astype(str)
        d["y"] = d.label.astype(int)
        d["study"] = 1
        par = list(range(len(d)))
        seen = {}

        def root(i):
            while par[i] != i:
                i = par[i]
            return i

        for i, r in enumerate(d.itertuples()):
            a = np.load(r.path, mmap_mode="r")
            t = [hashlib.md5(np.ascontiguousarray(a[j]).tobytes()).hexdigest() for j in (5, len(a) // 2)] + [
                r.group,
                (r.center, patient(r.center, r.stem)),
                (r.center, patient(r.center, r.subject)),
            ]
            for k in t:
                if k in seen:
                    par[root(i)] = root(seen[k])
                seen.setdefault(k, i)
        d["pid"] = [f"S{root(i):03d}" for i in range(len(d))]
    g = d.groupby("pid")
    assert (g.y.nunique() == 1).all() and (g.center.nunique() == 1).all()
    return g.agg(
        center=("center", "first"), y=("y", "first"), study=("study", "max"), recs=("rec", list)
    ).reset_index()


def windows(which, p):
    """NWIN evenly spaced 10-s windows, microvolts at 200 Hz, and site mask"""
    if which == "union":
        idx = windows.idx
        W = np.concatenate([np.load(REPO / f"data/windows/{r}.npy", mmap_mode="r") for r in p.recs])
        K = np.concatenate([np.tile(idx[r]["mask"], (idx[r]["n"], 1)) for r in p.recs])
        j = np.linspace(0, len(W) - 1, NWIN).round().astype(int)
        return W[j].astype(np.float32), K[j]
    W = np.concatenate([np.load(r, mmap_mode="r")[:80] for r in p.recs])[:80]
    j = np.linspace(0, len(W) - 1, NWIN).round().astype(int)
    x = np.clip(resample_poly(W[j] * 1e6, 8, 5, axis=-1), -3000, 3000).astype(np.float32)
    return x, np.ones((NWIN, 19), bool)


windows.idx = json.load(open(REPO / "data/windows_index.json"))


@torch.no_grad()
def inputs(which, pt):
    f = REPO / f"data/front_{which}.npy"
    if f.exists():
        X = np.load(f, mmap_mode="r")
        assert len(X) == len(pt)
        return X
    m = load("tuh_distill_r0").to(DEV)
    t = f.with_suffix(".tmp.npy")
    X = np.lib.format.open_memmap(t, "w+", np.float16, (len(pt), NWIN, 19, 3, 2000))
    for i, p in enumerate(pt.itertuples()):
        x, k = windows(which, p)
        X[i] = m.front(torch.from_numpy(x).to(DEV), torch.from_numpy(k).to(DEV))[0].half().cpu().numpy()
    X.flush()
    t.rename(f)
    return np.load(f, mmap_mode="r")


def pool(h):
    return torch.cat(
        [h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)], -1
    )  # 1,920


def ridge(A, Y, K, seed):
    """Balanced logistic regression, strength by inner folds; fitted in the span of the training rows (exact for L2)."""
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A = (A - mu) / sd
    V = np.linalg.svd(A, full_matrices=False)[2]
    B = A @ V.T
    fit = lambda i, C: LogisticRegression(C=C, max_iter=3000).fit(
        B[i], Y[i], sample_weight=balance(K[i], Y[i])
    )
    S = {}
    cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(B, [f"{a}{b}" for a, b in zip(K, Y)]))
    for C in CS:
        q = np.zeros(len(Y))
        for a, b in cv:
            q[b] = fit(a, C).decision_function(B[b])
        S[C] = np.mean([roc_auc_score(Y[K == k], q[K == k]) for k in np.unique(K)])
    m = fit(np.arange(len(Y)), max(S, key=S.get))
    return mu, sd, m.coef_[0] @ V, m.intercept_[0]


def run(name, mode, X, Z, y, c, tr, te, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = make(name, mode)
    head = WarmHead(*ridge(Z[tr].mean(1), y[tr], c[tr], seed)).to(DEV)
    opt = torch.optim.AdamW(
        [dict(params=list(head.parameters()), lr=LR_HEAD)] + groups(enc, mode, LR_ENC), weight_decay=0.01
    )
    P = [p for g in opt.param_groups for p in g["params"]]
    per = max(1, len(tr) // BS)
    steps = EPOCHS * per
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / (0.1 * steps)) * 0.5 * (1 + np.cos(np.pi * s / steps))
    )
    w = balance(c[tr], y[tr])
    w = w / w.sum()
    code = np.unique(c, return_inverse=True)[1]
    out = {}

    def score():
        head.eval()
        q = []
        with torch.no_grad():
            for k in range(0, len(te), 8):
                x = torch.from_numpy(X[te[k : k + 8]].astype(np.float32)).to(DEV)
                q.append(head(pool(enc(x.flatten(0, 1))).view(len(x), NWIN, -1)).cpu().numpy())
        head.train()
        return np.concatenate(q)

    head.eval()
    out[0] = np.concatenate([head(torch.from_numpy(Z[te]).to(DEV)).detach().cpu().numpy()])
    head.train()
    for s in range(steps):
        i = rng.choice(tr, BS, p=w)
        j = np.sort(rng.random((BS, NWIN)).argsort(1)[:, :PER], 1)
        x = (
            torch.from_numpy(np.stack([X[a][b] for a, b in zip(i, j)]).astype(np.float32))
            .to(DEV)
            .flatten(0, 1)
        )
        x = augment(x, torch.exp((torch.rand(BS, device=DEV) * 2 - 1) * np.log(2)).repeat_interleave(PER))
        z, t = head(
            pool(enc(x, torch.rand(len(x), 19, 40, device=DEV) < 0.15)).view(BS, PER, -1)
        ), torch.from_numpy(y[i]).float().to(DEV)
        loss = F.binary_cross_entropy_with_logits(z, t) + rank_loss(z, t, torch.from_numpy(code[i]).to(DEV))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(P, 1.0)
        opt.step()
        sch.step()
        if (s + 1) / per in MARKS:
            out[(s + 1) // per] = score()
    return out


def folds(pt, rep):
    s = pt.center + pt.y.astype(str) + pt.study.astype(str)
    return list(StratifiedKFold(5, shuffle=True, random_state=100 + rep).split(s, s))


def within(d, col="p"):
    return np.mean([roc_auc_score(g.y, g[col]) for _, g in d.groupby("center")])


if __name__ == "__main__":
    which, rep, name, modes = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    pt = cohort2(which)
    y, c = pt.y.to_numpy(), pt.center.to_numpy()
    X = inputs(which, pt)
    enc = load(name).enc.to(DEV)
    seed = int(name[-1])
    with torch.no_grad():
        Z = np.stack(
            [
                pool(enc(torch.from_numpy(X[i].astype(np.float32)).to(DEV))).cpu().numpy()
                for i in range(len(pt))
            ]
        )
    for mode in modes:
        f = REPO / f"results/{which}_{rep}_{name}_{mode}.csv"
        f.parent.mkdir(exist_ok=True)
        t0 = time.time()
        R = []
        if f.exists():
            continue
        jobs = [("cv", k, tr, te) for k, (tr, te) in enumerate(folds(pt, rep))] + (
            [
                (f"{a}>{b}", 0, np.flatnonzero(c == a), np.flatnonzero(c == b))
                for a, b in (("IHBAS", "MAX"), ("MAX", "IHBAS"))
            ]
            if rep == 0
            else []
        )
        for split, k, tr, te in jobs:
            assert not set(pt.pid[tr]) & set(pt.pid[te])
            for e, p in run(name, mode, X, Z, y, c, tr, te, seed).items():
                R.append(
                    pd.DataFrame(
                        dict(
                            split=split,
                            fold=k,
                            epoch=e,
                            pid=pt.pid[te],
                            center=c[te],
                            study=pt.study[te],
                            y=y[te],
                            p=p,
                        )
                    )
                )
        R = pd.concat(R)
        R.to_csv(f, index=False)
        v = R[R.split == "cv"]
        print(
            which,
            rep,
            name,
            mode,
            {
                int(e): {h: round(roc_auc_score(u.y, u.p), 3) for h, u in g.groupby("center")}
                for e, g in v.groupby("epoch")
            },
            {
                (s, int(e)): round(roc_auc_score(g.y, g.p), 3)
                for (s, e), g in R[R.split != "cv"].groupby(["split", "epoch"])
                if e != 5
            },
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
