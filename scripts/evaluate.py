"""Evaluate a stage-1 model on the test jobs (job % 5 == 4): posterior means of the generated truth OO1 and (grp_oo_s) of
the exact score s = w_I/w_E, for x and for the mirrored event P x; parity-symmetrised <O>_sym = (<O>(x) - <O>(Px)) / 2.
Metric: unbinned signal-only F = (sum wI f)^2 / sum wE f^2 / sum wE (per unit SM yield), as in H+2j ideal_targets.py.
References on the same events: grouped truth OO1, the exact w_I/w_E ceiling, and the job-fold cINN's unfolded <O1>_sym
(window rows), paired by bootstrap.
usage: evaluate.py CACHE RUN [N_DRAWS]
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unshower.backbone import mirror  # noqa: E402
from unshower.model import TokenCINN  # noqa: E402

cache, run = sys.argv[1], Path(sys.argv[2])
ND = int(sys.argv[3]) if len(sys.argv) > 3 else 20
dev = "cuda" if torch.cuda.is_available() else "cpu"
C = np.load(cache)
te = np.flatnonzero(C["split"] == 2)
ck = torch.load(run / "best.pt", map_location=dev)
model = TokenCINN(**ck["cfg"]).to(dev).eval()
model.load_state_dict(ck["model"])
mu, sd, target = np.asarray(ck["mu"]), np.asarray(ck["sd"]), ck["target"]
print(f"model {run} (epoch {ck['epoch']}, val {ck['val']:.4f}, target {target}); test events {len(te)}, draws {ND}", flush=True)

P4 = torch.tensor(C["p4"][te], device=dev)
TY = torch.tensor(C["types"][te], dtype=torch.long, device=dev)
MK = TY > 0
cols = {"O1": 14, "O2": 15} if target != "grp" else {}
if target == "grp_oo_s":
    cols["s"] = 16
torch.manual_seed(11)
means = {k: np.zeros((2, len(te))) for k in cols}
for i in range(0, len(te), 2048):
    s = slice(i, i + 2048)
    for m, p4 in enumerate((P4[s], mirror(P4[s]))):
        y = model.sample(p4, TY[s], MK[s], ND).cpu().numpy() * sd + mu
        for k, c in cols.items():
            v = np.sinh(y[..., c]) if k == "s" else y[..., c]
            means[k][m, s] = v.mean(1)

wE, wI = C["wE"][te], C["wI"][te]
win = np.isfinite(C["cinn_O1sym"][te])
rng = np.random.default_rng(5)


def F(f, m):
    a, b = wE[m], wI[m]
    return (np.sum(b * f[m]) ** 2 / np.sum(a * f[m] ** 2)) / np.sum(a)


def Fb(f, m, k):
    a, b = k * wE[m], k * wI[m]
    return (np.sum(b * f[m]) ** 2 / np.sum(a * f[m] ** 2)) / np.sum(a)


obs = {"truth O1 (grouped)": C["oo"][te, 0], "exact w_I/w_E": wI / wE}
for k in cols:
    if k == "O2":
        continue
    obs[f"<{k}> (x only)"] = means[k][0]
    obs[f"<{k}>_sym"] = 0.5 * (means[k][0] - means[k][1])
obs["cINN unfolded <O1>_sym (12.1)"] = np.nan_to_num(C["cinn_O1sym"][te])
lines = [f"test events {len(te)} (window rows with a cINN value: {win.sum()}); draws {ND}; exact sum wI^2/wE/sum wE (window) "
         f"{np.sum(wI[win] ** 2 / wE[win]) / np.sum(wE[win]):.4f}"]
for name, f in obs.items():
    allv = "" if name.startswith("cINN") else f"all test {F(f, np.ones(len(te), bool)):.4f}   "
    lines.append(f"{name:32s} {allv}window {F(f, win):.4f}")
ref = obs["cINN unfolded <O1>_sym (12.1)"]
for name in [n for n in obs if n.endswith("_sym") and not n.startswith("cINN")]:
    d = []
    for _ in range(300):
        k = rng.poisson(1.0, win.sum())
        d.append(Fb(obs[name], win, k) - Fb(ref, win, k))
    lines.append(f"paired {name} - cINN <O1>_sym (window): {F(obs[name], win) - F(ref, win):+.4f} +- {np.std(d):.4f}")
if "O1" in cols:
    tO = C["oo"][te, 0]
    lines.append(f"calibration: SM-weighted mean O1 truth {np.average(tO, weights=wE):+.4f}, <O1>(x) {np.average(means['O1'][0], weights=wE):+.4f}; "
                 f"corr(<O1>_sym, truth O1) {np.corrcoef(obs['<O1>_sym'], tO)[0, 1]:.3f}")
txt = "\n".join(lines)
(run / f"eval_{ND}draws.txt").write_text(txt + "\n")
np.savez(run / f"eval_{ND}draws.npz", job_id=C["job_id"][te], event_index=C["event_index"][te],
         **{f"{k}_x": v[0] for k, v in means.items()}, **{f"{k}_Px": v[1] for k, v in means.items()})
print(txt, flush=True)
