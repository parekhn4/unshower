"""Train the token-conditioned flow (stage 1) on the build_stage1.py cache.

Targets (--target):  grp      = the cINN's 14 grouped-truth columns
                     grp_oo   = + truth OO1, OO2 (grouped, HEFT)          -> posterior mean = E_SM[O_grp | x]
                     grp_oo_s = + asinh(w_I / w_E), the exact CP score    -> posterior mean of w_I/w_E = E[w_I|x]/E[w_E|x],
                                the optimal observable (Fisher information enters through the target, posterior stays calibrated)
Weights: SM, w_E / (w_E + w_I + w_O) (the sample is generated at (1,1)), clipped at 0, train mean 1.
Splits by job (cache 'split'): 0 train, 1 val (early-stopping choice of best.pt), 2 test (never touched here).
Resumes from RUN/latest.pt; stops with exit code 99 after --max-minutes so a batch chain can resubmit; writes RUN/done at the end.
usage: train.py CACHE RUN [options]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unshower.model import TokenCINN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cache"); ap.add_argument("run")
ap.add_argument("--target", default="grp_oo_s", choices=["grp", "grp_oo", "grp_oo_s"])
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--n-blocks", type=int, default=32)
ap.add_argument("--d-model", type=int, default=128)
ap.add_argument("--enc-blocks", type=int, default=4)
ap.add_argument("--cond-width", type=int, default=256)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--max-minutes", type=float, default=1e9)
ap.add_argument("--max-events", type=int, default=0, help="smoke tests: use only the first N train and N/4 val events")
a = ap.parse_args()
run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()

C = np.load(a.cache)
split = C["split"]
Y = [C["y"]]
if a.target in ("grp_oo", "grp_oo_s"):
    Y.append(C["oo"])
if a.target == "grp_oo_s":
    Y.append(np.arcsinh(C["wI"] / C["wE"])[:, None].astype(np.float32))
Y = np.concatenate(Y, 1).astype(np.float32)
w = np.clip(C["wE"] / (C["wE"] + C["wI"] + C["wO"]), 0, None)
tr, va = np.flatnonzero(split == 0), np.flatnonzero(split == 1)
if a.max_events:
    tr, va = tr[:a.max_events], va[:max(a.max_events // 4, 1)]
w = w / w[tr].mean()
mu, sd = Y[tr].mean(0), Y[tr].std(0) + 1e-6
Ys = (Y - mu) / sd
print(f"target {a.target}: dim {Y.shape[1]}; train {len(tr)}, val {len(va)}; device {dev}", flush=True)

T = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=dev)
P4, TY, MK = T(C["p4"]), T(C["types"], torch.long), T(C["types"] > 0, torch.bool)
YT, WT = T(Ys), T(w)

cfg = dict(target_dim=Y.shape[1], n_blocks=a.n_blocks, cond_width=a.cond_width,
           encoder=dict(d_model=a.d_model, n_blocks=a.enc_blocks))
torch.manual_seed(a.seed); np.random.seed(a.seed)
model = TokenCINN(**cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
lr_at = lambda ep: a.lr * (ep + 1) / a.warmup if ep < a.warmup else a.lr * 0.5 * (1 + math.cos(math.pi * (ep - a.warmup) / max(a.epochs - a.warmup, 1)))
state = dict(epoch=0, best=float("inf"), best_epoch=-1, hist=[])
latest = run / "latest.pt"
if latest.exists():
    ck = torch.load(latest, map_location=dev)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
    print(f"resumed at epoch {state['epoch']} (best val {state['best']:.4f} at epoch {state['best_epoch']})", flush=True)
else:
    sub = tr[:200_000]
    model.encoder.scaler.fit(P4[sub], TY[sub], MK[sub])
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)


def wnll(idx, train):
    model.train(train)
    tot, wsum, bad = 0.0, 0.0, 0
    order = np.random.permutation(idx) if train else idx
    bs = a.batch if train else 4 * a.batch
    for i in range(0, len(order), bs):
        j = torch.tensor(order[i:i + bs], device=dev)
        with torch.set_grad_enabled(train):
            nll = model.nll(YT[j], P4[j], TY[j], MK[j])
            loss = (WT[j] * nll).sum() / WT[j].sum()
        if not torch.isfinite(loss):
            bad += 1
            continue
        if train:
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        tot += loss.item() * WT[j].sum().item(); wsum += WT[j].sum().item()
    return tot / max(wsum, 1e-12), bad


meta = dict(vars(a), cfg=cfg, mu=mu.tolist(), sd=sd.tolist())
(run / "meta.json").write_text(json.dumps(meta, indent=1))
while state["epoch"] < a.epochs:
    ep = state["epoch"]
    for g in opt.param_groups:
        g["lr"] = lr_at(ep)
    te = time.time()
    tl, tb = wnll(tr, True)
    vl, vb = wnll(va, False)
    if tb > 100 or vb:
        print(f"epoch {ep}: {tb} non-finite train batches, {vb} non-finite val batches: stopping", flush=True)
        sys.exit(2)
    state["hist"].append((ep, tl, vl))
    state["epoch"] = ep + 1
    if vl < state["best"]:
        state["best"], state["best_epoch"] = vl, ep
        torch.save(dict(model=model.state_dict(), cfg=cfg, mu=mu, sd=sd, target=a.target, epoch=ep, val=vl), run / "best.pt")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state), latest)
    print(f"epoch {ep} lr {lr_at(ep):.2e} train {tl:.4f} val {vl:.4f} best {state['best']:.4f}@{state['best_epoch']} "
          f"bad {tb} {time.time() - te:.0f}s", flush=True)
    if (time.time() - t0) / 60 > a.max_minutes and state["epoch"] < a.epochs:
        print("time budget reached: exiting for resubmission", flush=True)
        sys.exit(99)
(run / "done").write_text(f"best val {state['best']:.5f} at epoch {state['best_epoch']}\n")
print("done", flush=True)
