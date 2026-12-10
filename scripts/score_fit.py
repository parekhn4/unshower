"""Score every fit-window row of Pratik's fit table with a trained Unshower model (section-12.1 format for build_learned.py).

Rows: HiggsPlus2Jets sec121 `pre/win/<sample>.h5` (row = index into fit_tokens/<sample>.npz; signal: Pratik's test jobs only).
Tokens as in build_stage1.py (photons and diphoton rescaled to m_yy = 125). Per row, N posterior draws for x and for the mirror P x:
  O1sym_EFT = (<s>(x) - <s>(Px)) / 2  with s = w_I / w_E (generated as asinh s)     -> the fit's rhoI
  O2_EFT    = (<OO2>(x) + <OO2>(Px)) / 2  (generated grouped truth OO2, P-even)   -> the fit's rhoO
  also O1x_EFT = <s>(x), O1grp_EFT = (<OO1>(x) - <OO1>(Px)) / 2 (generated grouped OO1).
Writes OUT/<sample>_<TAG>.npz with job_id, event_index, row, m_yy and the columns above.
usage: score_fit.py RUN OUT TAG [N_DRAWS]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unshower.backbone import mirror  # noqa: E402
from unshower.model import TokenCINN  # noqa: E402

run, out, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ND = int(sys.argv[4]) if len(sys.argv) > 4 else 20
out.mkdir(parents=True, exist_ok=True)
S = Path("/mnt/scratch/parekhn4/sec121")
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(run / "best.pt", map_location=dev)
assert ck["target"] == "grp_oo_s", "score_fit.py needs a grp_oo_s model (generated OO1, OO2 and the exact score)"
model = TokenCINN(**ck["cfg"]).to(dev).eval()
model.load_state_dict(ck["model"])
mu, sd = np.asarray(ck["mu"]), np.asarray(ck["sd"])
torch.manual_seed(17)
samples = sorted(p.stem for p in (S / "pre/win").glob("*.h5"))
print(f"model {run} epoch {ck['epoch']}; samples {samples}; draws {ND}; device {dev}", flush=True)
for smp in samples:
    m = pd.read_hdf(S / f"pre/win/{smp}.h5", key="events")[["job_id", "event_index", "row", "m_yy"]]
    t = np.load(S / f"fit_tokens/{smp}.npz")
    r = m["row"].to_numpy()
    assert np.array_equal(t["job_id"][r], m["job_id"].to_numpy()), f"{smp}: job_id mismatch between window rows and tokens"
    p4 = t["p4"][r].astype(np.float64)
    ty = t["types"][r].astype(np.int64)
    gam, dip = ty == 8, ty == 12
    pdp = p4[np.arange(len(p4)), dip.argmax(1)]
    mgg = np.sqrt(np.maximum(pdp[:, 3] ** 2 - (pdp[:, :3] ** 2).sum(1), 1e-6))
    p4 = (p4 * np.where(gam | dip, (125.0 / mgg)[:, None], 1.0)[..., None]).astype(np.float32)
    res = {k: np.zeros((2, len(r))) for k in ("s", "O1", "O2")}
    for i in range(0, len(r), 4096):
        sl = slice(i, i + 4096)
        P = torch.tensor(p4[sl], device=dev)
        T = torch.tensor(ty[sl], device=dev)
        M = T > 0
        for mm, pp in enumerate((P, mirror(P))):
            y = model.sample(pp, T, M, ND).cpu().numpy() * sd + mu
            res["O1"][mm, sl] = y[..., 14].mean(1)
            res["O2"][mm, sl] = y[..., 15].mean(1)
            res["s"][mm, sl] = np.sinh(y[..., 16]).mean(1)
    cols = dict(O1sym_EFT=0.5 * (res["s"][0] - res["s"][1]), O2_EFT=0.5 * (res["O2"][0] + res["O2"][1]), O1x_EFT=res["s"][0],
                O1grp_EFT=0.5 * (res["O1"][0] - res["O1"][1]))
    assert all(np.isfinite(v).all() for v in cols.values()), f"{smp}: non-finite scores"
    np.savez(out / f"{smp}_{tag}.npz", job_id=m["job_id"].to_numpy(), event_index=m["event_index"].to_numpy(), row=r,
             m_yy=m["m_yy"].to_numpy(), **{k: v.astype(np.float64) for k, v in cols.items()})
    print(f"{smp}: {len(r)} rows; <O1sym> mean {cols['O1sym_EFT'].mean():+.4f} sd {cols['O1sym_EFT'].std():.4f}; "
          f"<O2> mean {cols['O2_EFT'].mean():.3f}", flush=True)
print("done", flush=True)
