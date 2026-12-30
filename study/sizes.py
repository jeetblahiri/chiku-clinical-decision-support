"""Patient-mean features of other public-data Chiku encoders. python sizes.py NAME..."""

from window_embed import *
import encoders

RUN = encoders.RUNS
EX = {
    "chiku_t2_distill": "s4_distill_t2_w400k_r0",
    "chiku_t3_distill": "s4_distill_t3_w400k_r0",
    "chiku_s_muon": "s5_chiku_s_muon_w800k_r0",
    "chiku_s_adamw": "s5_chiku_s_adamw_w800k_r0",
    "chiku_m_muon": "s5_chiku_m_muon_w800k_r0",
    "chiku_m_muon1": "s5_chiku_m_muon_w800k_r1",
    "chiku_m_muon2": "s5_chiku_m_muon_w800k_r2",
    "chiku_s_muon1": "s5_chiku_s_muon_w800k_r1",
    "chiku_s_muon2": "s5_chiku_s_muon_w800k_r2",
}


def untrained(n):
    c = torch.load(RUN / EX[n[10:]] / "embed.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(1000)
    return encoders.build(c["arch"], c["size"], **c["kw"]).eval()


if __name__ == "__main__":
    pt = roster()
    for n in sys.argv[1:]:
        encoders.REG[n] = RUN / EX.get(n, "") / "embed.pt"
        m = (untrained(n) if n.startswith("untrained_") else load(n)).to(DEV)
        P = sum(p.numel() for p in m.enc.parameters())
        t = time.time()
        F = []
        with torch.no_grad():
            for r in pt.recs:
                x, k = patient_windows(r, 30)
                F.append(
                    pool(m.enc(m.front(torch.from_numpy(x).to(DEV), torch.from_numpy(k).to(DEV))[0]))
                    .float()
                    .mean(0)
                    .cpu()
                    .numpy()
                )
        np.savez(REPO / f"data/size_{n}.npz", X=np.stack(F), params=P)
        print(n, P, np.stack(F).shape, round(time.time() - t), "s", flush=True)
