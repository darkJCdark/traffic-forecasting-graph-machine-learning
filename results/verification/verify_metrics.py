"""Recomputes, on CPU and without retraining, every PEMS-04 figure that the paper
(Tables III-V) and the poster report from saved artifacts.

Run from the repository root:  python results/verification/verify_metrics.py
Writes results/verification/verification_metrics.json
"""
import csv, json, re
from collections import deque
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "external/STD-MAE/datasets/raw_data/PEMS04"
d = np.load(RAW / "PEMS04.npz")["data"][:, :, 0].astype(float)  # flow channel
T, N = d.shape
ntr, nte = int(0.6 * T), int(0.8 * T)       # chronological 60/20/20 (protocol.yaml)
SPW = 288 * 7                                # 5-min slots per week
anchors = np.arange(nte, T - 11)             # 3,388 common test anchors
Y = np.stack([d[a:a + 12] for a in anchors])

def metrics(p, y):
    k = y != 0                                # zero readings masked (Configuration 2)
    e = np.abs(p - y)[k]
    return {"mae": round(float(e.mean()), 2),
            "rmse": round(float(np.sqrt(((p - y)[k] ** 2).mean())), 2),
            "mape_pct": round(float((e / y[k]).mean() * 100), 2)}

out = {"n_test_anchors": int(len(anchors))}
mu, sd = d[:ntr].mean(), d[:ntr].std()
out["train_flow_mean"], out["train_flow_std"] = round(float(mu), 2), round(float(sd), 2)

# STAEformer (saved predictions)
S = np.load(ROOT / "predictions/staeformer_preds.npy").astype(float)
out["staeformer"] = metrics(S, Y)

# PDFormer: first-run predictions carry an extra denormalization (pred = y*sd + mu)
P = np.load(ROOT / "predictions/pdformer_preds.npy").astype(float)
out["pdformer_raw"] = {"min": round(float(P.min()), 1), "max": round(float(P.max()), 1),
                       "mean_ratio_pred_over_obs": round(float(P.mean() / Y.mean()), 2),
                       "corr": round(float(np.corrcoef(P.ravel()[::50], Y.ravel()[::50])[0, 1]), 3)}
out["pdformer_rescaled_train_stats"] = metrics((P - mu) / sd, Y)
out["pdformer_rescaled_full_series_stats"] = metrics((P - d.mean()) / d.std(), Y)

# Logged loss check: Huber(delta=2) on the doubly denormalized scale ~ 2*sd*MAE
log = (ROOT / "logs/pdformer_train.log").read_text(encoding="utf-8", errors="ignore")
ep = re.findall(r"Epoch \[(\d+)/200\] train_loss=([\d.]+) val_loss=([\d.]+)", log)
e, tl, vl = ep[-1]
out["pdformer_last_logged_epoch"] = {"epoch": int(e), "train_loss": float(tl), "val_loss": float(vl),
    "implied_train_mae": round((float(tl) + 2) / (2 * sd), 2),
    "implied_val_mae": round((float(vl) + 2) / (2 * sd), 2)}

# Weekly historical average: per-sensor mean per slot of the week, training data, zeros excluded
prof = np.zeros((SPW, N))
for s in range(SPW):
    v = d[np.arange(s, ntr, SPW)]; k = v > 0
    prof[s] = (v * k).sum(0) / np.maximum(k.sum(0), 1)
out["weekly_historical_average"] = metrics(np.stack([prof[np.arange(a, a + 12) % SPW] for a in anchors]), Y)
X = np.stack([d[a - 12:a] for a in anchors])
out["window_historical_average_protocol"] = metrics(np.repeat(X.mean(1, keepdims=True), 12, 1), Y)

# Graph: edges, components, PDFormer far_mask_delta=7 blocked pairs (hop >= 7 or unreachable)
rows = list(csv.reader(open(RAW / "PEMS04.csv")))[1:]
adj = [[] for _ in range(N)]
und = set()
for r in rows:
    a, b = int(r[0]), int(r[1]); und.add(tuple(sorted((a, b)))); adj[a].append(b); adj[b].append(a)
hops = np.full((N, N), np.inf)
for s in range(N):
    hops[s, s] = 0; q = deque([s])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if hops[s, w] == np.inf: hops[s, w] = hops[s, u] + 1; q.append(w)
comp = len({tuple(np.where(np.isfinite(hops[i]))[0][:1]) for i in range(N)})
out["graph"] = {"nodes": N, "edges": len(und), "components": comp,
                "density_pct": round(100 * len(und) / (N * (N - 1) / 2), 2),
                "pdformer_mask_blocked_pairs_pct": round(float(100 * (hops >= 7).mean()), 1)}
out["flow"] = {"timesteps": T, "max": float(d.max()), "test_max": float(d[nte:].max()),
               "mean": round(float(d.mean()), 1), "std": round(float(d.std()), 1)}
json.dump(out, open(Path(__file__).with_name("verification_metrics.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
