"""Continue Chiku's own pretraining on one hospital's unlabelled archive. python site_ssl.py OUT ARCHIVES(0|1|0,1) [SAMPLES] [ENC]"""

from seq_core import *
from chiku.train import build_optimizer, lr_at


def arc(ss):
    X, K, P = [], [], []
    for s in ss:
        m = np.load(Z / f"arc_{s}_meta.npz")
        n = int(m["n"])
        X.append(torch.from_numpy(np.load(Z / f"arc_{s}.npy", mmap_mode="r")[:n].copy()).to(DEV))
        K.append(m["mask"])
        P.append(np.char.add(s, m["person"].astype(str)))
    return torch.cat(X), torch.from_numpy(np.concatenate(K)).to(DEV), np.concatenate(P)


def val(m, X, K, I):
    m.eval()
    o = []
    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(777)
        for i in I.split(128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o.append(float(m.pretrain_loss(X[i].float() / 10, K[i])[0]))
    m.train()
    return round(float(np.mean(o)), 4)


if __name__ == "__main__":
    out, ss = sys.argv[1], sys.argv[2].split(",")
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 400000
    enc = sys.argv[4] if len(sys.argv) > 4 else "S0"
    t = time.time()
    torch.manual_seed(0)
    ck = torch.load(RUN / ENC[enc] / "embed.pt", map_location="cpu", weights_only=False)
    m = load(enc).float()
    X, K, P = arc(["0", "1"])
    up = np.unique(P)
    h = np.array([int(__import__("hashlib").sha256(u.encode()).hexdigest(), 16) % 20 == 0 for u in up])
    isv = np.isin(P, up[h])
    site = np.array([p[0] for p in P])
    V = {
        s: torch.from_numpy(np.random.default_rng(0).choice(np.flatnonzero(isv & (site == s)), 2048)).to(DEV)
        for s in "01"
    }
    tr = [torch.from_numpy(np.flatnonzero(~isv & (site == s))).to(DEV) for s in ss]
    named = [(n, p) for n, p in m.named_parameters() if not n.startswith("teacher.")]
    [p.requires_grad_(True) for _, p in named]
    opt = build_optimizer(named, "muon", 4.5e-4, m.d, 0.05, 0.95, "mup", "cuda")
    S = N // 128
    print(out, "start loss IHBAS", val(m, X, K, V["0"]), "MAX", val(m, X, K, V["1"]), "steps", S, flush=True)
    g = torch.Generator(device=DEV).manual_seed(0)
    for q in range(S):
        for z in opt.param_groups:
            z["lr"] = lr_at(q, S, 4.5e-4) * z["lr_mult"]
        i = torch.cat([a[torch.randint(len(a), (128 // len(tr),), device=DEV, generator=g)] for a in tr])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            L, _ = m.pretrain_loss(X[i].float() / 10, K[i], q / S)
        L.backward()
        nn.utils.clip_grad_norm_([p for _, p in named], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (q + 1) % (S // 4) == 0:
            print(
                out,
                q + 1,
                "loss IHBAS",
                val(m, X, K, V["0"]),
                "MAX",
                val(m, X, K, V["1"]),
                round(time.time() - t),
                "s",
                flush=True,
            )
    d = RUN / out
    d.mkdir(exist_ok=True)
    torch.save(
        {"arch": ck["arch"], "size": ck["size"], "kw": ck["kw"], "state": m.state_dict()}, d / "embed.pt"
    )
    print(out, "saved", flush=True)
