"""CPU, no retraining. (1) Checks the PDFormer normalisation constants two independent ways.
(2) Moving-block bootstrap (Kunsch, 1989) of the test-set MAE of the saved predictions.
Run from the repo root (or set INFOSOFT_ROOT). Writes results/verification/uncertainty.json"""
import json, os
from pathlib import Path
import numpy as np
ROOT = Path(os.environ.get("INFOSOFT_ROOT", Path(__file__).resolve().parents[2]))
raw = np.load(ROOT/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.npz")["data"]
T, N, _ = raw.shape; SPW = 288*7
train_end = round(T*0.6); val_end = train_end + round(T*0.2)          # src/preprocessor/splits.py
out = {"train_end": int(train_end), "val_end": int(val_end), "raw_dtype": str(raw.dtype)}
# --- (1a) scaler exactly as src/preprocessor writes it: ZScoreScaler.fit(raw[:train_end,:,0])
tv = raw[:train_end, :, 0]
mu32, sd32 = float(tv.mean()), float(tv.std())
mu64, sd64 = float(tv.astype(np.float64).mean()), float(tv.astype(np.float64).std())
out["scaler_code_path"] = {"mean": mu32, "std": sd32}; out["scaler_float64"] = {"mean": mu64, "std": sd64}
d = raw[:, :, 0].astype(np.float64)
anc = np.arange(val_end, T-11); Y = np.stack([d[a:a+12] for a in anc])
S = np.load(ROOT/"predictions/staeformer_preds.npy").astype(np.float64)
P = np.load(ROOT/"predictions/pdformer_preds.npy").astype(np.float64)
# --- (1b) independent estimate: P = sd*y + mu, and S ~ y  =>  OLS of P on S
k = Y != 0
A = np.vstack([S[k], np.ones(k.sum())]).T
slope, icpt = np.linalg.lstsq(A, P[k], rcond=None)[0]
out["ols_P_on_STAEformer"] = {"slope": float(slope), "intercept": float(icpt)}
def met(p, y):
    m = y != 0; e = (p-y)[m]
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())), "mape_pct": float((np.abs(e)/y[m]).mean()*100)}
R = (P-mu32)/sd32
out["pdformer_rescored_code_scaler"] = met(R, Y)
out["pdformer_rescored_ols_scaler"] = met((P-icpt)/slope, Y)
out["pdformer_rescored_float64_scaler"] = met((P-mu64)/sd64, Y)
out["mean_bias_rescored_minus_observed"] = float((R-Y)[k].mean())
# --- weekly HA (DCRNN): per-sensor mean per slot of the week, train only, zeros excluded
prof = np.zeros((SPW, N))
for s in range(SPW):
    v = d[np.arange(s, train_end, SPW)]; kk = v > 0
    prof[s] = (v*kk).sum(0)/np.maximum(kk.sum(0), 1)
W = np.stack([prof[np.arange(a, a+12) % SPW] for a in anc])
# --- (2) moving-block bootstrap over anchors, block = 288 (one day: the series' period)
def per_anchor(p):
    e = np.abs(p-Y)*k
    return e.sum((1, 2)), k.sum((1, 2)).astype(float)
sums = {n: per_anchor(p) for n, p in [("weekly_HA", W), ("STAEformer", S), ("PDFormer_rescored", R)]}
n = len(anc); L = 288; nb = int(np.ceil(n/L)); rng = np.random.default_rng(42); B = 4000
def mae(name, idx): s, c = sums[name]; return s[idx].sum()/c[idx].sum()
res = {"mae": {m: [] for m in sums}, "red_STAE": [], "red_PDF": [], "diff_STAE_minus_PDF": []}
for _ in range(B):
    st = rng.integers(0, n-L+1, nb); idx = np.concatenate([np.arange(a, a+L) for a in st])[:n]
    m = {name: mae(name, idx) for name in sums}
    for name in sums: res["mae"][name].append(m[name])
    res["red_STAE"].append(1-m["STAEformer"]/m["weekly_HA"]); res["red_PDF"].append(1-m["PDFormer_rescored"]/m["weekly_HA"])
    res["diff_STAE_minus_PDF"].append(m["STAEformer"]-m["PDFormer_rescored"])
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
out["bootstrap"] = {"block_len": L, "B": B, "n_anchors": int(n),
  "mae_point": {nm: float(mae(nm, np.arange(n))) for nm in sums},
  "mae_ci95": {nm: ci(res["mae"][nm]) for nm in sums},
  "reduction_vs_weekly_STAEformer_ci95": ci(res["red_STAE"]), "reduction_vs_weekly_PDFormer_ci95": ci(res["red_PDF"]),
  "mae_diff_STAEformer_minus_PDFormer_ci95": ci(res["diff_STAE_minus_PDF"]),
  "mae_diff_point": float(mae("STAEformer", np.arange(n))-mae("PDFormer_rescored", np.arange(n)))}
json.dump(out, open(ROOT/"results/verification/uncertainty.json" if (ROOT/"results/verification").exists() else "uncertainty.json", "w"), indent=2)
print(json.dumps(out, indent=1))
