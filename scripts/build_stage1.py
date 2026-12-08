"""Stage-1 dataset cache: Pratik's reco tokens + the grouped hard-scatter truth of the cINN + truth OO + exact weights.

Rows = our hs events (signal_h0123j_v2, pass_reco, >= 2 partons, grouped truth), the same as the job-fold cINN:
  train/val table : HiggsPlus2Jets runs/hs_sm_hsum_32b_jobfold/preprocessed.h5 (Pratik's jobs % 5 in {0,1,2,3})
  test table      : oo_signal_h0123j/hsum/pre_hs_grp_hsum_pratiktest.h5         (jobs % 5 == 4)
Truth y = the cINN's 14 encoded grouped-truth columns (y_0..y_13), plus OO1/OO2 (HEFT, grouped, paper frame) from the b1
truth file. Weights w_E, w_I, w_O are helicity summed. Tokens = Pratik's fit tokens (diphoton, 2 photons, up to 6 jets
>= 20 GeV), photons and diphoton rescaled to m_yy = 125 (his networks are m_yy blind). Split by job: 0 train (job % 5 in
0-2), 1 val (3), 2 test (4). Test rows also carry the job-fold cINN's 12.1 unfolded <O1>_sym where it exists (window).
usage: build_stage1.py OUT_NPZ
"""
import sys

import numpy as np
import pandas as pd

H = "/mnt/home/parekhn4"
TRAIN = f"{H}/HiggsPlus2Jets/runs/hs_sm_hsum_32b_jobfold/preprocessed.h5"
TEST = f"{H}/oo_signal_h0123j/hsum/pre_hs_grp_hsum_pratiktest.h5"
OO = f"{H}/oo_signal_h0123j/b1/at_1_bt_1_passreco_oo_truth_b1.h5"
TOK = "/mnt/scratch/parekhn4/sec121/fit_tokens/ggh_at1bt0.npz"
JF = "/mnt/scratch/parekhn4/sec121/red_jf/ggh_at1bt0_hs_sm_hsum_32b_jobfold.npz"
out = sys.argv[1]


def key(j, e):
    return np.asarray(j).astype(np.int64) * 10 ** 9 + np.asarray(e).astype(np.int64)


cols = [f"y_{i}" for i in range(14)] + ["AUX_job_id", "AUX_event_index", "AUX_event_id", "AUX_w_even", "AUX_w_int", "AUX_w_odd"]
d = pd.concat([pd.read_hdf(TRAIN, key="at_1_bt_1")[cols], pd.read_hdf(TEST, key="at_1_bt_1")[cols]], ignore_index=True)
n0 = len(d)
d = d.drop_duplicates(["AUX_job_id", "AUX_event_index"])
print(f"hs rows {n0}, unique {len(d)}", flush=True)
d = d[d.AUX_w_even > 0]
oo = pd.read_hdf(OO, key="events").set_index("AUX_event_id")[["OO1_EFT", "OO2_EFT"]]
d = d.join(oo, on="AUX_event_id")
miss = d.OO1_EFT.isna() | d.OO2_EFT.isna() | ~np.isfinite(d.OO1_EFT) | ~np.isfinite(d.OO2_EFT)
print(f"w_even > 0: {len(d)}; without a finite truth OO: {miss.sum()} (dropped)", flush=True)
d = d[~miss].reset_index(drop=True)

z = np.load(TOK)
zk = key(z["job_id"], z["event_index"])
dk = key(d.AUX_job_id, d.AUX_event_index)
o = np.argsort(zk)
p = np.clip(np.searchsorted(zk[o], dk), 0, len(zk) - 1)
hit = zk[o][p] == dk
print(f"token rows {len(zk)}; hs rows matched to a token row: {hit.sum()} / {len(dk)}", flush=True)
d, r = d[hit].reset_index(drop=True), o[p][hit]
p4 = z["p4"][r].astype(np.float64)
ty = z["types"][r].astype(np.int8)
gam = ty == 8
dip = ty == 12
assert (gam.sum(1) == 2).all() and (dip.sum(1) == 1).all(), "every event needs 2 photons and 1 diphoton token"
pd_ = p4[np.arange(len(p4)), dip.argmax(1)]
mgg = np.sqrt(np.maximum(pd_[:, 3] ** 2 - (pd_[:, :3] ** 2).sum(1), 1e-6))
sc = np.where(gam | dip, (125.0 / mgg)[:, None], 1.0)
p4 = (p4 * sc[..., None]).astype(np.float32)
print(f"m_yy before rescale: median {np.median(mgg):.2f}, 5-95% {np.percentile(mgg, 5):.1f}-{np.percentile(mgg, 95):.1f} GeV", flush=True)

job = d.AUX_job_id.to_numpy()
split = np.where(job % 5 == 4, 2, np.where(job % 5 == 3, 1, 0)).astype(np.int8)
jf = np.load(JF)
print(f"cINN 12.1 file keys: {jf.files}", flush=True)
jk = key(jf["job_id"], jf["event_index"])
jo = np.argsort(jk)
jp = np.clip(np.searchsorted(jk[jo], key(job, d.AUX_event_index)), 0, len(jk) - 1)
jh = (jk[jo][jp] == key(job, d.AUX_event_index)) & (split == 2)
cinn = np.full(len(d), np.nan, np.float32)
cinn[jh] = jf["O1sym_EFT"][jo][jp][jh]
print(f"rows: train {np.sum(split == 0)}, val {np.sum(split == 1)}, test {np.sum(split == 2)}; test with a cINN value (window): {jh.sum()}", flush=True)
np.savez(out, p4=p4, types=ty, y=d[[f"y_{i}" for i in range(14)]].to_numpy(np.float32),
         oo=d[["OO1_EFT", "OO2_EFT"]].to_numpy(np.float32),
         wE=d.AUX_w_even.to_numpy(np.float64), wI=d.AUX_w_int.to_numpy(np.float64), wO=d.AUX_w_odd.to_numpy(np.float64),
         job_id=job, event_index=d.AUX_event_index.to_numpy(), event_id=d.AUX_event_id.to_numpy(), split=split,
         cinn_O1sym=cinn, m_yy=mgg.astype(np.float32))
print(f"wrote {out}", flush=True)
