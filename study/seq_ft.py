"""End-to-end fine-tuning of the encoder. python seq_ft.py grid LR | hosp ENC INIT(pub|tuep) GAIN(0|1) PARTITIONS(e.g. 0,1) | pre ENC"""

from seq_core import *
import json, os
from ridge_ import ridge, balance
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold

FL = [1, 0, 6, 5, 4, 3, 2, 11, 10, 9, 8, 7, 16, 15, 14, 13, 12, 18, 17]
BS, NW = 32, 8


class Head(nn.Module):
    def __init__(s, mu, sd, w, b):
        super().__init__()
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=DEV)
        s.mu, s.sd = t(mu), t(sd)
        s.w = nn.Parameter(t(w))
        s.b = nn.Parameter(t(b))

    def forward(s, r):
        return ((r - s.mu) / s.sd).clamp(-8, 8) @ s.w + s.b


class Bank:
    def __init__(s, n):
        d = Data(n)
        s.X = torch.from_numpy(np.array(d.X)).to(DEV)
        s.K = torch.from_numpy(d.mask).to(DEV)
        s.ok = d.ok


def feats(m, B, idx):
    m.eval()
    O = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in idx:
            x = B.X[int(i)].float() / 10
            O.append(pool(m.enc(m.front(x, B.K[int(i)].expand(90, 19))[0]).float()).mean(0))
    return torch.stack(O)


def windows_(m, h, B, idx):
    m.eval()
    O = []
    with torch.no_grad():
        for i in idx:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = pool(m.enc(m.front(B.X[int(i)].float() / 10, B.K[int(i)].expand(90, 19))[0]).float())
            O.append(torch.cat([((r.float() - h.mu) / h.sd) @ h.w + h.b, h(r.float().mean(0))[None]]))
    return torch.stack(O).cpu().numpy()


def tune(enc, B, idx, y, k, R0, lr, ep, seed, gain=False, marks=()):
    """warm-started head + all encoder weights; idx rows of B, R0 their frozen features. Returns model, head, scores at marks through cb"""
    torch.manual_seed(seed)
    m = load(enc) if isinstance(enc, str) else enc
    [p.requires_grad_(True) for p in m.enc.parameters()]
    head = Head(*ridge(R0.astype(float), y, k, seed))
    opt = torch.optim.AdamW(
        [dict(params=m.enc.parameters(), lr=lr), dict(params=head.parameters(), lr=2e-5)], weight_decay=0.01
    )
    S = ep * max(1, len(idx) // BS)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda q: min(1, (q + 1) / (0.1 * S)) * 0.5 * (1 + np.cos(np.pi * q / S))
    )
    p = torch.tensor(balance(k, y), dtype=torch.float)
    I = torch.tensor(idx)
    Y = torch.tensor(y, dtype=torch.float, device=DEV)
    kc = torch.tensor(np.unique(k, return_inverse=True)[1], device=DEV)
    g = torch.Generator().manual_seed(seed)
    m.enc.train()
    for q in range(S):
        j = torch.multinomial(p, BS, True, generator=g)
        w = torch.rand(BS, 90, generator=g).argsort(1)[:, :NW]
        x = B.X[I[j][:, None].expand(-1, NW).to(DEV), w.to(DEV)].float() / 10
        mk = B.K[I[j].to(DEV)][:, None].expand(-1, NW, -1)
        f = torch.rand(BS, generator=g) < 0.5
        x[f.to(DEV)] = x[f.to(DEV)][:, :, FL]
        mk = mk.clone()
        mk[f.to(DEV)] = mk[f.to(DEV)][:, :, FL]
        if gain:
            x = x * torch.exp((torch.rand(BS, 1, 1, 1, device=DEV) * 2 - 1) * np.log(2))
        with torch.no_grad():
            v = m.front(x.flatten(0, 1), mk.flatten(0, 1))[0]
        hide = torch.rand(v.shape[0], 19, 40, device=DEV) < 0.1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m.enc(v, hide)
        s = head(pool(h.float()).view(BS, NW, -1).mean(1))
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
    a = sys.argv
    if a[1] in ("grid", "pre"):
        B = Bank("tuep")
        z = np.load(Z / "tuep_meta.npz")
        pid, y = z["pid"], z["y"]
        ok = B.ok
        up = np.unique(pid[ok])
        py = np.array([y[pid == p][0] for p in up])
        if a[1] == "grid":
            lr = float(a[2])
            R0 = np.load(Z / "feat_S0_tuep.npz")["X"]
            for ep in (5, 15):
                o0, o = np.zeros(len(up)), np.zeros(len(up))
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(py, py):
                    i = ok[np.isin(pid[ok], up[tr])]
                    j = ok[np.isin(pid[ok], up[te])]
                    mu, sd, w, b = ridge(R0[i].astype(float), y[i], np.array(["a"] * len(i)), 0)
                    s0 = (R0[j] - mu) / sd @ w
                    m, h = tune("S0", B, i, y[i], np.array(["a"] * len(i)), R0[i], lr, ep, 0)
                    s = h(feats(m, B, j)).detach().cpu().numpy()
                    for q in te:
                        e = pid[j] == up[q]
                        o0[q], o[q] = s0[e].mean(), s[e].mean()
                print(
                    f"grid lr {lr} epochs {ep}: frozen {auc(py, o0):.3f} tuned {auc(py, o):.3f} {time.time() - t:.0f}s",
                    flush=True,
                )
        else:
            lr, ep = json.load(open(Z / "m4.json"))
            R0 = np.load(Z / f"feat_{a[2]}_tuep.npz")["X"]
            m, h = tune(a[2], B, ok, y[ok], np.array(["a"] * len(ok)), R0[ok], lr, ep, 0)
            torch.save(m.enc.state_dict(), Z / f"tuep_{a[2]}.pt")
            print("saved", a[2], round(time.time() - t), "s")
    else:
        n, init, gain, parts = a[2], a[3], a[4] == "1", [int(v) for v in a[5].split(",")]
        lr, ep = json.load(open(Z / "m4.json"))
        L = np.load(Z / "labels.npz")
        y, c, FO = L["y"], L["c"].astype(str), L["fold"]
        B = Bank("hosp")
        all_ = np.arange(len(y))

        def fresh():
            m = load(n)
            if init == "tuep":
                m.enc.load_state_dict(torch.load(Z / f"tuep_{n}.pt", map_location=DEV))
            return m

        R0 = (
            np.load(Z / f"feat_{n}_hosp.npz")["X"] if init == "pub" else feats(fresh(), B, all_).cpu().numpy()
        )
        tag = f"M4_{n}_{init}_{int(gain)}"
        for r in parts:
            P, P0, W = np.zeros(len(y)), np.zeros(len(y)), np.zeros((len(y), 90), np.float32)
            for f in range(5):
                tr, te = np.flatnonzero(FO[r] != f), np.flatnonzero(FO[r] == f)
                mu, sd, w, b = ridge(R0[tr].astype(float), y[tr], c[tr], r)
                q = lambda s, u: (s - u.mean()) / u.std()
                P0[te] = q((R0[te] - mu) / sd @ w, (R0[tr] - mu) / sd @ w)
                m, h = tune(fresh(), B, tr, y[tr], c[tr], R0[tr], lr, ep, r)
                v = windows_(m, h, B, te)
                W[te], P[te] = v[:, :90], v[:, 90]
                print(tag, r, f, f"{time.time() - t:.0f}s", flush=True)
            A = lambda s: np.mean([auc(y[c == g], s[c == g]) for g in ("0", "1")])
            print(
                tag,
                "partition",
                r,
                f"frozen {A(P0):.3f} tuned {A(P):.3f} sum {A(P0 + P / P.std()):.3f} {time.time() - t:.0f}s",
                flush=True,
            )
            np.savez(Z / f"{tag}_p{r}.npz", P=P, P0=P0, W=W)
