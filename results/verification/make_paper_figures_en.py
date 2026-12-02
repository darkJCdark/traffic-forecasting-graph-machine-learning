"""English paper figures (CPU): Fig 2b STAEformer training curve; Fig 3 sensor-0 observed vs STAEformer vs rescaled PDFormer.
Run from repo root: python results/verification/make_paper_figures_en.py"""
import re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R=Path(__file__).resolve().parents[2]
OUT=Path(__file__).with_name('figures'); OUT.mkdir(exist_ok=True)
log=(R/"logs/staeformer_train.log").read_text(encoding="utf-8",errors="ignore")
ep=[(int(e),float(t),float(v)) for e,t,v in re.findall(r"Epoch (\d+)\s+Train Loss = ([\d.]+) Val Loss = ([\d.]+)",log)]
e,tr,va=map(np.array,zip(*ep)); best=int(e[np.argmin(va)])
plt.figure(figsize=(6,3.6)); plt.plot(e,tr,label="Train loss (Huber)",color="#1f77b4"); plt.plot(e,va,label="Validation loss (Huber)",color="#ff7f0e")
plt.axvline(best,color="gray",ls=":",lw=1,label=f"Best epoch {best}")
plt.title("STAEformer learning curve (frozen protocol)",fontsize=10); plt.xlabel("Epoch"); plt.ylabel("Huber loss (vehicles)")
plt.legend(fontsize=8); plt.grid(True,ls="--",alpha=.6); plt.tight_layout(); plt.savefig(str(OUT/"fig2b_en.png"),dpi=200); plt.close()
print(best,int(e.max()))
d=np.load(R/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.npz")["data"][:,:,0].astype(float)
T=len(d);ntr,nte=int(.6*T),int(.8*T);mu,sd=d[:ntr].mean(),d[:ntr].std()
anch=np.arange(nte,T-11);Y=np.stack([d[a:a+12] for a in anch])
S=np.load(R/"predictions/staeformer_preds.npy").astype(float);P=np.load(R/"predictions/pdformer_preds.npy").astype(float);Pc=(P-mu)/sd
n=576;x=np.arange(n)/288
plt.figure(figsize=(7,3)); plt.plot(x,Y[:n,2,0],color="black",lw=.9,label="Observed")
plt.plot(x,S[:n,2,0],color="#C2368F",lw=1.6,label="STAEformer"); plt.plot(x,Pc[:n,2,0],color="#E8830C",lw=1.4,ls="--",label="PDFormer (rescaled)")
plt.xlabel("Days of the test set (horizon step 3 = 15 min)"); plt.ylabel("Flow (vehicles)"); plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(str(OUT/"fig3_en.png"),dpi=200); plt.close()
