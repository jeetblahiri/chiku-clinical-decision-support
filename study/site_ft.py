"""Hospital-specific fine-tuning. python site_ft.py feats ENC | frozen ENC | tune ENC PARTITION ARMS(joint,own,ownsteps,other)"""

from seq_ft import *
from concurrent.futures import ProcessPoolExecutor

ENC.update({k: k for k in ("A0", "A1", "AB", "A0t", "A1t")})
L = np.load(Z / "labels.npz")
y, c, FO = L["y"], L["c"].astype(str), L["fold"]


def keep():
    g = np.load(Z / "group.npy")
    k = np.ones(len(y), bool)
    for u in np.unique(g):
        i = np.flatnonzero(g == u)
        if len(i) > 1:
            k[i if len(set(y[i])) > 1 else i[1:]] = False
    return k


KEEP = keep()


def folds(r, f, h):
    te = np.flatnonzero((FO[r] == f) & (c == h) & KEEP)
    tr = np.flatnonzero((FO[r] != f) & KEEP)
    return tr, te


def cut(tr, h, r):
    """joint training set cut to the size of own, same share of each hospital x class"""
    g = np.random.default_rng(r)
    q = (c[tr] == h).sum() / len(tr)
    return np.sort(
        np.concatenate(
            [
                g.permutation(tr[(c[tr] == a) & (y[tr] == b)])[
                    : round(q * ((c[tr] == a) & (y[tr] == b)).sum())
                ]
                for a in "01"
                for b in (0, 1)
            ]
        )
    )


def fz(a):
    n, r, f, h, arm = a
    X = np.load(Z / f"feat_{n}_hosp.npz")["X"].astype(float)
    tr, te = folds(r, f, h)
    tr = {
        "joint": tr,
        "own": tr[c[tr] == h],
        "other": np.flatnonzero((c != h) & KEEP),
        "joint cut": cut(tr, h, r),
    }[arm]
    mu, sd, w, b = ridge(X[tr], y[tr], c[tr], r)
    s = (X[tr] - mu) / sd @ w + b
    return arm, r, te, ((X[te] - mu) / sd @ w + b - s.mean()) / s.std()


def go(m, B, idx, k, seed, lr, S, head):
    """tune() of seq_ft with a given number of updates and a given head"""
    torch.manual_seed(seed)
    [p.requires_grad_(True) for p in m.enc.parameters()]
    Y0 = y[idx]
    opt = torch.optim.AdamW(
        [dict(params=m.enc.parameters(), lr=lr), dict(params=head.parameters(), lr=2e-5)], weight_decay=0.01
    )
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda q: min(1, (q + 1) / (0.1 * S)) * 0.5 * (1 + np.cos(np.pi * q / S))
    )
    p = torch.tensor(balance(k, Y0), dtype=torch.float)
    I = torch.tensor(idx)
    Y = torch.tensor(Y0, dtype=torch.float, device=DEV)
    kc = torch.tensor(np.unique(k, return_inverse=True)[1], device=DEV)
    g = torch.Generator().manual_seed(seed)
    m.enc.train()
    for q in range(S):
        j = torch.multinomial(p, BS, True, generator=g)
        w = torch.rand(BS, 90, generator=g).argsort(1)[:, :NW]
        x = B.X[I[j][:, None].expand(-1, NW).to(DEV), w.to(DEV)].float() / 10
        mk = B.K[I[j].to(DEV)][:, None].expand(-1, NW, -1).clone()
        f = (torch.rand(BS, generator=g) < 0.5).to(DEV)
        x[f] = x[f][:, :, FL]
        mk[f] = mk[f][:, :, FL]
        with torch.no_grad():
            v = m.front(x.flatten(0, 1), mk.flatten(0, 1))[0]
        hide = torch.rand(v.shape[0], 19, 40, device=DEV) < 0.1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = m.enc(v, hide)
        s = head(pool(e.float()).view(BS, NW, -1).mean(1))
        yy = Y[j]
        M = (yy[:, None] > yy[None]) & (kc[j][:, None] == kc[j][None])
        loss = F.binary_cross_entropy_with_logits(s, yy) + (
            F.softplus(-(s[:, None] - s[None]))[M].mean() if M.any() else 0
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([*m.enc.parameters(), *head.parameters()], 1.0)
        opt.step()
        sch.step()
    return m, head


if __name__ == "__main__":
    t = time.time()
    mode, n = sys.argv[1:3]
    A = lambda s, h: auc(y[(c == h) & KEEP], s[(c == h) & KEEP])
    if mode == "feats":
        np.savez(Z / f"feat_{n}_hosp.npz", X=feats(load(n), Bank("hosp"), np.arange(len(y))).cpu().numpy())
        print(n, "features", round(time.time() - t), "s")
    elif mode == "frozen":
        arms = ("joint", "own", "joint cut", "other")
        P = {a: np.zeros((5, len(y))) for a in arms}
        with ProcessPoolExecutor(8) as ex:
            for a, r, te, p in ex.map(
                fz, [(n, r, f, h, a) for a in arms for r in range(5) for f in range(5) for h in "01"]
            ):
                P[a][r, te] = p
        np.savez(Z / f"fz_{n}.npz", **P)
        print(
            "\n".join(
                f"{n} frozen {a:10} IHBAS {np.mean([A(s, '0') for s in P[a]]):.3f} MAX {np.mean([A(s, '1') for s in P[a]]):.3f}"
                for a in arms
            ),
            f"{time.time() - t:.0f}s",
            flush=True,
        )
    else:
        r, arms = int(sys.argv[3]), sys.argv[4].split(",")
        lr, ep = 3e-5, 15
        B = Bank("hosp")
        R0 = np.load(Z / f"feat_{n}_hosp.npz")["X"]
        P = {}
        put = lambda a, te, m, h, tr: P.setdefault(a, np.zeros(len(y))).__setitem__(
            te, windows_(m, h, B, te)[:, 90]
        )
        hd = lambda i: Head(*ridge(R0[i].astype(float), y[i], c[i], r))
        st = lambda i, e: e * max(1, len(i) // BS)
        if "other" in arms:
            for h in "01":
                tr = np.flatnonzero((c != h) & KEEP)
                m, q = go(load(n), B, tr, c[tr], r, lr, st(tr, ep), hd(tr))
                put("other", np.flatnonzero((c == h) & KEEP), m, q, tr)
        for f in range(5):
            tr = folds(r, f, "0")[0]
            if "joint" in arms:
                m, q = go(load(n), B, tr, c[tr], r, lr, st(tr, ep), hd(tr))
                s0 = (
                    {k: v.clone() for k, v in m.enc.state_dict().items()},
                    {k: v.clone() for k, v in q.state_dict().items()},
                )
                for h in "01":
                    put("joint", folds(r, f, h)[1], m, q, tr)
                for h in "01":
                    o = tr[c[tr] == h]
                    m.enc.load_state_dict(s0[0])
                    q.load_state_dict(s0[1])
                    go(m, B, o, c[o], r + 50, lr, st(o, 5), q)
                    put("joint then own", folds(r, f, h)[1], m, q, o)
            for a, S in (("own", None), ("ownsteps", st(tr, ep))):
                if a in arms:
                    for h in "01":
                        o = tr[c[tr] == h]
                        m, q = go(load(n), B, o, c[o], r, lr, S or st(o, ep), hd(o))
                        put(a, folds(r, f, h)[1], m, q, o)
            print(n, r, f, f"{time.time() - t:.0f}s", flush=True)
        np.savez(Z / f"tn_{n}_{r}_{'-'.join(arms)}.npz", **P)
        print(
            "\n".join(
                f"{n} tuned p{r} {a:15} IHBAS {A(s, '0'):.3f} MAX {A(s, '1'):.3f}" for a, s in P.items()
            ),
            flush=True,
        )
