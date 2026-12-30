"""Light fine-tuning. python finetune.py ENCODER MODE [MODE...]   modes: head last1 last2 lora_c clinic (= full), all with the same clinical recipe; full = plain recipe.
MODE@25 trains on 25% of the labelled patients (cross-validation only).
Patient-level loss: several windows per patient, averaged (or attention-pooled) into one logit.
The schedule is fixed in advance; nothing is selected on test patients."""

import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import REPO, balance, cauc, cohort, patients
from encoders import load

DEV, NWIN, PER, BS = "mps", 30, 4, 32
CFG = dict(
    attn=dict(epochs=30, lr_head=1e-3, lr_enc=0),
    last=dict(epochs=15, lr_head=1e-3, lr_enc=2e-4),
    lora=dict(epochs=15, lr_head=1e-3, lr_enc=1e-3),
    full=dict(epochs=15, lr_head=1e-3, lr_enc=1e-4),
    clinic=dict(epochs=20, lr_head=3e-4, lr_enc=1e-4),
)
CFG |= {m: CFG["clinic"] for m in ("head", "last1", "last2")} | dict(
    lora_c=dict(epochs=20, lr_head=3e-4, lr_enc=5e-4)
)
LADDER = ("head", "last1", "last2", "lora_c", "clinic")
MARKS = (0, 5, 10, 20)  # 0 = the frozen classifier every ladder model starts from
#         # epochs whose held-out scores are kept; the choice is cross-fitted in stats.py


class WarmHead(nn.Module):
    """Starts as the frozen logistic classifier on the patient mean (uniform attention, fitted weights), then learns."""

    def __init__(self, mu, sd, coef, bias):
        super().__init__()
        d = len(mu)
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
        self.register_buffer("mu", t(mu))
        self.register_buffer("sd", t(sd))
        self.o = nn.Linear(d, 1)
        self.drop = nn.Dropout(0.1)
        self.v, self.u, self.w = nn.Linear(d, 32), nn.Linear(d, 32), nn.Linear(32, 1)
        nn.init.zeros_(self.w.weight)
        nn.init.zeros_(self.w.bias)
        with torch.no_grad():
            self.o.weight.copy_(t(coef)[None])
            self.o.bias.fill_(float(bias))

    def forward(self, z):
        z = (z - self.mu) / self.sd
        a = torch.softmax(self.w(torch.tanh(self.v(z)) * torch.sigmoid(self.u(z))), 1)
        return self.o(self.drop((a * z).sum(1))).squeeze(-1)


def warm(Z, y, c, tr, seed):
    """Balanced logistic regression on training patients; its strength comes from inner folds of the same patients."""
    from sklearn.linear_model import LogisticRegression

    M = Z[tr].mean(1)
    mu, sd = M.mean(0), M.std(0) + 1e-6
    A, Y, K = (M - mu) / sd, y[tr], c[tr]
    fit = lambda i, C: LogisticRegression(C=C, max_iter=3000).fit(
        A[i], Y[i], sample_weight=balance(K[i], Y[i])
    )
    cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(A, [f"{a}{b}" for a, b in zip(K, Y)]))
    S = {}
    for C in (1e-3, 1e-2, 1e-1, 1.0):
        q = np.zeros(len(Y))
        for a, b in cv:
            q[b] = fit(a, C).decision_function(A[b])
        S[C] = cauc(Y, q, K)
    m = fit(np.arange(len(Y)), max(S, key=S.get))
    return WarmHead(mu, sd, m.coef_[0], m.intercept_[0])


class LoRA(nn.Module):
    def __init__(self, base, r=4):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(base.in_features, r) / base.in_features**0.5)
        self.b = nn.Parameter(torch.zeros(r, base.out_features))

    def forward(self, x):
        return self.base(x) + 2 * (x @ self.a) @ self.b


class Head(nn.Module):
    """Gated attention pooling over a patient's windows, then a linear layer."""

    def __init__(self, d, attn):
        super().__init__()
        self.n, self.drop, self.o = nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 1)
        self.attn = attn
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        if attn:
            self.v, self.u, self.w = nn.Linear(d, 32), nn.Linear(d, 32), nn.Linear(32, 1)

    def forward(self, z):  # [patients, windows, d]
        z = self.n(z)
        a = (
            torch.softmax(self.w(torch.tanh(self.v(z)) * torch.sigmoid(self.u(z))), 1)
            if self.attn
            else 1 / z.shape[1]
        )
        return self.o(self.drop((a * z).sum(1))).squeeze(-1)


@torch.no_grad()
def inputs(d, pt):
    """Fixed physics front end, computed once: [patients, NWIN, 19, 3, 2000] float16."""
    f = REPO / "data/front_inputs.npy"
    key = REPO / "data/front_pids.npy"
    if f.exists() and list(np.load(key, allow_pickle=True)) == list(pt.pid):
        return np.load(f, mmap_mode="r")
    import json

    idx = json.load(open(REPO / "data/windows_index.json"))
    m = load("tuh_distill_r0").to(DEV)
    X = np.lib.format.open_memmap(f, "w+", np.float16, (len(pt), NWIN, 19, 3, 2000))
    for i, p in enumerate(pt.pid):
        W, K = [], []
        for r in d.rec[d.pid == p]:
            w = np.load(REPO / f"data/windows/{r}.npy", mmap_mode="r")
            W.append(w)
            K.append(np.tile(idx[r]["mask"], (len(w), 1)))
        n = sum(map(len, W))
        j = np.linspace(0, n - 1, NWIN).round().astype(int)
        W, K = np.concatenate(W)[j], np.concatenate(K)[j]
        X[i] = (
            m.front(torch.from_numpy(W.astype(np.float32)).to(DEV), torch.from_numpy(K).to(DEV))[0]
            .half()
            .cpu()
            .numpy()
        )
    X.flush()
    np.save(key, pt.pid.to_numpy())
    return X


def augment(x, g):
    """Random recording gain (0.5 to 2) on potential and Laplacian, exact through the soft clip; the innovation is scale-free."""
    c = 15.0
    v = c * torch.atanh((x[:, :, :2] / c).clamp(-0.999, 0.999)) * g[:, None, None, None]
    return torch.cat([c * torch.tanh(v / c), x[:, :, 2:]], 2)


def rank_loss(z, y, cen):
    """Every epilepsy patient should score above every mimicker of the SAME hospital."""
    m = (y[:, None] > y[None]) & (cen[:, None] == cen[None])
    return F.softplus(-(z[:, None] - z[None])[m]).mean() if m.any() else z.sum() * 0


def pool(h):
    return torch.cat([h.mean((1, 2)), h.amax((1, 2))], -1)


def make(name, mode):
    enc = load(name).enc.to(DEV)
    for p in enc.parameters():
        p.requires_grad_(mode in ("full", "clinic"))
    if mode in ("last1", "last2"):
        for p in [*enc.blocks[-int(mode[-1]) :].parameters(), *enc.norm.parameters()]:
            p.requires_grad_(True)
    if mode == "last":
        for p in [*enc.blocks[-1].parameters(), *enc.norm.parameters()]:
            p.requires_grad_(True)
    if mode in ("lora", "lora_c"):
        for b in enc.blocks:
            for q in (b.at, b.as_):
                q.qkv, q.o = LoRA(q.qkv).to(DEV), LoRA(q.o).to(DEV)
            b.m.fc1, b.m.fc2 = LoRA(b.m.fc1).to(DEV), LoRA(b.m.fc2).to(DEV)
    return enc


def groups(enc, mode, lr):
    """Trainable weights; in the ladder, earlier layers move more slowly (decay 0.7 per layer)."""
    L, G = len(enc.blocks), {}
    for n, p in enc.named_parameters():
        if not p.requires_grad:
            continue
        k = L - 1 - int(n.split(".")[1]) if n.startswith("blocks.") else 0 if n.startswith("norm") else L
        G.setdefault(k if mode in ("last1", "last2", "clinic") else 0, []).append(p)
    return [dict(params=v, lr=lr * 0.7**k) for k, v in G.items()]


def train_predict(name, mode, X, y, c, tr, te, seed, Z=None, marks=MARKS):
    """-> {epoch: score per test patient}"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg, clin = CFG[mode], mode in LADDER
    enc = None if mode == "attn" else make(name, mode)
    head = (warm(Z, y, c, tr, seed) if clin else Head(96, mode == "attn")).to(DEV)
    G = [dict(params=list(head.parameters()), lr=cfg["lr_head"])] + (
        groups(enc, mode, cfg["lr_enc"]) if enc else []
    )
    P = [p for g in G for p in g["params"]]
    opt = torch.optim.AdamW(G, weight_decay=0.01 if clin else 0.05)
    per = max(1, len(tr) // BS)
    steps = cfg["epochs"] * per
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / (0.1 * steps)) * 0.5 * (1 + np.cos(np.pi * s / steps))
    )
    w = balance(c[tr], y[tr])
    w = w / w.sum()
    code = np.unique(c, return_inverse=True)[1]
    out, tl = {}, []

    def feats(i, j, train=False):
        if enc is None:
            return torch.from_numpy(Z[i[:, None], j]).to(DEV)
        x = (
            torch.from_numpy(np.stack([X[a][b] for a, b in zip(i, j)]).astype(np.float32))
            .to(DEV)
            .flatten(0, 1)
        )
        hide = None
        if train and clin:
            x = augment(
                x,
                torch.exp((torch.rand(len(i), device=DEV) * 2 - 1) * np.log(2)).repeat_interleave(j.shape[1]),
            )
            hide = torch.rand(len(x), 19, 40, device=DEV) < 0.15  # token masking, as in pretraining
        return pool(enc(x, hide)).view(len(i), -1, 96)

    def score():
        head.eval()
        q = []
        with torch.no_grad():
            for k in range(0, len(te), 8):
                a = te[k : k + 8]
                q.append(torch.sigmoid(head(feats(a, np.tile(np.arange(NWIN), (len(a), 1))))).cpu().numpy())
        head.train()
        return np.concatenate(q)

    n = NWIN if enc is None else PER
    if clin and 0 in marks:
        out[0] = score()
    for s in range(steps):
        i = rng.choice(tr, BS, p=w)
        j = np.sort(rng.random((BS, NWIN)).argsort(1)[:, :n], 1)  # balanced sampling
        z, t = head(feats(i, j, True)), torch.from_numpy(y[i]).float().to(DEV)
        loss = F.binary_cross_entropy_with_logits(z, t)
        if clin:
            loss = loss + rank_loss(z, t, torch.from_numpy(code[i]).to(DEV))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(P, 1.0)
        opt.step()
        sch.step()
        tl.append(loss.detach())
        ep = (s + 1) / per
        if ep in marks or s == steps - 1:
            out[int(round(ep))] = score()
    train_predict.loss = float(torch.stack(tl[:per]).mean()), float(torch.stack(tl[-per:]).mean())
    return out if clin or mode == "full" else {max(out): out[max(out)]}


def main():
    name, modes = sys.argv[1], sys.argv[2:]
    d = cohort()
    pt = patients(d)
    y, c = pt.y.to_numpy(), pt.center.to_numpy()
    X = inputs(d, pt)
    Z = None
    if any(m.partition("@")[0] in LADDER + ("attn",) for m in modes):
        enc = load(name).enc.to(DEV)
        with torch.no_grad():
            Z = np.stack(
                [
                    pool(enc(torch.from_numpy(X[i].astype(np.float32)).to(DEV))).cpu().numpy()
                    for i in range(len(pt))
                ]
            )
    dev, ext = np.flatnonzero(c != "Medicade"), np.flatnonzero(c == "Medicade")
    seed = int(name[-1])
    s = np.array([f"{i}{j}" for i, j in zip(c[dev], y[dev])])
    R = []
    for tag in modes:
        mode, _, frac = tag.partition("@")
        if (REPO / f"results/ft_{name}_{tag}.csv").exists():
            print(name, tag, "exists")
            continue
        t0 = time.time()
        add = lambda split, te, q, fold=-1: R.extend(
            pd.DataFrame(
                dict(
                    model=f"{name}:{tag}",
                    split=split,
                    rep=seed,
                    fold=fold,
                    epoch=e,
                    pid=pt.pid.to_numpy()[te],
                    center=c[te],
                    y=y[te],
                    p=p,
                )
            )
            for e, p in q.items()
        )
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(dev, s)):
            if frac:
                tr = np.concatenate(
                    [
                        np.random.default_rng(seed * 10 + k).permutation(tr[s[tr] == u])[
                            : max(4, round((s[tr] == u).sum() * int(frac) / 100))
                        ]
                        for u in np.unique(s)
                    ]
                )
            add("cv", dev[te], train_predict(name, mode, X, y, c, dev[tr], dev[te], seed, Z), k)
        if not frac:
            for a, b in (("IHBAS", "MAX"), ("MAX", "IHBAS")):
                te = np.flatnonzero(c == b)
                add(
                    f"{a}>{b}",
                    te,
                    train_predict(name, mode, X, y, c, np.flatnonzero(c == a), te, seed, Z, (0,)),
                )
            add("external", ext, train_predict(name, mode, X, y, c, dev, ext, seed, Z))
        g = pd.concat([r for r in R if r.model.iloc[0].endswith(":" + tag)])
        g_last = g[g.epoch == g.epoch.max()]
        v = g_last[g_last.split == "cv"]
        print(
            f"{name:16}{tag:10} centre-strat {cauc(v.y.to_numpy(), v.p.to_numpy(), v.center.to_numpy()):.3f}",
            {k: round(roc_auc_score(h.y, h.p), 3) for k, h in g_last[g_last.split != "cv"].groupby("split")},
            "loss %.2f>%.2f" % train_predict.loss,
            f"{time.time()-t0:.0f}s",
            flush=True,
        )
        g.to_csv(REPO / f"results/ft_{name}_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
