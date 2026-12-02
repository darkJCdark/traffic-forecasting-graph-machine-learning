"""CPU re-run (numpy + scipy.sparse, no GPU) of the Configuration-1 GCN of the notebook
(Entregable_4_Grupo_5.ipynb cells 9-27): 2 x GCNConv(32) + Linear(3), MSE, Adam 1e-3, batch 128, 100 epochs,
12-step input -> 3-step output, zeros interpolated, 60/20/20, z-score from train.
Usage: python gcn_seeds.py SEED [EPOCHS]. Writes gcn_seed_<SEED>.json next to the script's results dir."""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np, scipy.sparse as sp
ROOT = Path(os.environ.get("INFOSOFT_ROOT", Path(__file__).resolve().parents[2]))
seed = int(sys.argv[1]); EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
raw = np.load(ROOT/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.npz")["data"].astype(np.float64)
T, N, C = raw.shape
# --- notebook cell 9: linear interpolation of zero flow
flow = raw[:, :, 0].copy()
for n in range(N):
    s = flow[:, n]; m = s == 0
    if m.any() and not m.all(): i = np.arange(T); s[m] = np.interp(i[m], i[~m], s[~m])
ntr = int(T*.6); nva = int(T*.2)
tr, va, te = flow[:ntr], flow[ntr:ntr+nva], flow[ntr+nva:]
mean, std = tr.mean(), tr.std() + 1e-8      # cell 11: mean over (time, nodes) of channel 0
def windows(a):
    n = a.shape[0]-23
    X = np.stack([a[t:t+12] for t in range(n)]).transpose(0, 2, 1)          # (S,N,12)
    Y = np.stack([a[t+12:t+15] for t in range(n)]).transpose(0, 2, 1)       # (S,N,3)  horizon = 3
    return X.astype(np.float32), Y.astype(np.float32)
Xtr, Ytr = windows((tr-mean)/std); Xva, Yva = windows((va-mean)/std); Xte, Yte = windows((te-mean)/std)
# --- cell 14: gaussian-weighted symmetric adjacency, edges = nonzeros of the binary one
rows = list(csv.reader(open(ROOT/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.csv")))[1:]
f = np.array([int(r[0]) for r in rows]); t_ = np.array([int(r[1]) for r in rows]); cost = np.array([float(r[2]) for r in rows])
sigma2 = cost.std()**2; w = np.exp(-(cost**2)/sigma2)
A = np.zeros((N, N)); Ab = np.zeros((N, N))
for a, b, ww in zip(f, t_, w): A[a, b] = ww; A[b, a] = ww; Ab[a, b] = 1; Ab[b, a] = 1
Aw = A*(Ab > 0) + np.eye(N)                                   # GCNConv: add self-loops with weight 1
deg = Aw.sum(0); dinv = deg**-0.5
Ahat = sp.csr_matrix((dinv[:, None]*Aw*dinv[None, :]).astype(np.float32))   # symmetric => Ahat^T = Ahat
def prop(Z):                                                  # Z: (B,N,F) -> Ahat applied on node axis
    B, n, F = Z.shape
    return np.asarray(Ahat @ Z.transpose(1, 0, 2).reshape(n, B*F)).reshape(n, B, F).transpose(1, 0, 2)
# --- init as PyTorch/PyG: glorot for GCNConv, kaiming_uniform(a=sqrt5) for Linear
rng = np.random.default_rng(seed)
glorot = lambda i, o: rng.uniform(-np.sqrt(6/(i+o)), np.sqrt(6/(i+o)), (i, o)).astype(np.float32)
lin = lambda i, o: rng.uniform(-1/np.sqrt(i), 1/np.sqrt(i), (i, o)).astype(np.float32)
P = {"W1": glorot(12, 32), "b1": np.zeros(32, np.float32), "W2": glorot(32, 32), "b2": np.zeros(32, np.float32),
     "W3": lin(32, 3), "b3": rng.uniform(-1/np.sqrt(32), 1/np.sqrt(32), 3).astype(np.float32)}
M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
def forward(X):
    Z1 = prop(X @ P["W1"]) + P["b1"]; H1 = np.maximum(Z1, 0)
    Z2 = prop(H1 @ P["W2"]) + P["b2"]; H2 = np.maximum(Z2, 0)
    return Z1, H1, Z2, H2, H2 @ P["W3"] + P["b3"]
t0 = time.time(); step = 0
for ep in range(EPOCHS):
    perm = rng.permutation(len(Xtr)); tot = 0.0
    for i in range(0, len(perm), 128):
        ix = perm[i:i+128]; X, Y = Xtr[ix], Ytr[ix]; B = len(ix)
        Z1, H1, Z2, H2, O = forward(X)
        dO = 2*(O-Y)/O.size; tot += float(((O-Y)**2).mean())*B
        G = {}
        G["W3"] = H2.reshape(-1, 32).T @ dO.reshape(-1, 3); G["b3"] = dO.sum((0, 1))
        dZ2 = (dO @ P["W3"].T)*(Z2 > 0); G["b2"] = dZ2.sum((0, 1)); dHW2 = prop(dZ2)
        G["W2"] = H1.reshape(-1, 32).T @ dHW2.reshape(-1, 32)
        dZ1 = (dHW2 @ P["W2"].T)*(Z1 > 0); G["b1"] = dZ1.sum((0, 1)); dXW1 = prop(dZ1)
        G["W1"] = X.reshape(-1, 12).T @ dXW1.reshape(-1, 32)
        step += 1
        for k in P:
            M[k] = 0.9*M[k] + 0.1*G[k]; V[k] = 0.999*V[k] + 0.001*G[k]**2
            P[k] -= 1e-3*(M[k]/(1-0.9**step))/(np.sqrt(V[k]/(1-0.999**step))+1e-8)
    if ep in (0, 4, 9) or (ep+1) % 25 == 0: print(f"seed {seed} ep {ep+1} train_mse {tot/len(Xtr):.4f} t={time.time()-t0:.0f}s", flush=True)
O = forward(Xte)[-1]
pred = np.maximum(O*std+mean, 0); true = Yte*std+mean            # cell 27: denormalise, clamp at 0, unmasked
e = pred-true
res = {"seed": seed, "epochs": EPOCHS, "n_test_windows": int(len(Xte)), "mae": float(np.abs(e).mean()),
       "rmse": float(np.sqrt((e**2).mean())), "mape_pct": float((np.abs(e)/np.where(true == 0, 1e-6, true)).mean()*100),
       "train_seconds": time.time()-t0}
print(json.dumps(res), flush=True)
json.dump(res, open(f"gcn_seed_{seed}.json", "w"))
