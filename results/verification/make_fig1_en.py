import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R=Path(__file__).resolve().parents[2]
OUT=Path(__file__).with_name('figures'); OUT.mkdir(exist_ok=True)
d=np.load(R/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.npz")["data"][:,:,0].astype(float)
import pandas as pd
e = pd.read_csv(R/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.csv")
ids = sorted(set(e["from"])|set(e["to"])); idx = {v:i for i,v in enumerate(ids)}; N=len(ids)
ei = np.array([[idx[a],idx[b]] for a,b in zip(e["from"],e["to"])])
par=list(range(N))
def fnd(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
for a,b in ei: par[fnd(a)]=fnd(b)
roots=sorted({fnd(i) for i in range(N)}); lab=np.array([roots.index(fnd(i)) for i in range(N)]); ncomp=len(roots)
rng=np.random.default_rng(4); pos=rng.random((N,2)); k=1/np.sqrt(N); t=.1
for it in range(300):
    dlt=pos[:,None]-pos[None]; dist=np.linalg.norm(dlt,axis=2)+1e-3
    f=(k*k/dist**2)[...,None]*dlt; disp=f.sum(1)
    for a,b in ei:
        v=pos[a]-pos[b]; dd=np.linalg.norm(v)+1e-3; fa=dd/k*v/dd*0+ (dd*dd/k)*v/dd
        disp[a]-=fa; disp[b]+=fa
    ln=np.linalg.norm(disp,axis=1)+1e-9; pos+=disp/ln[:,None]*np.minimum(ln,t)[:,None]; t*=.985

sizes=np.bincount(lab); big=sizes.argmax()
deg=np.bincount(ei.ravel(),minlength=N)
fig,axs=plt.subplots(3,1,figsize=(3.3,7.6),gridspec_kw={"height_ratios":[1,1.6,1]})
w=2016;xs=np.arange(w)/288
axs[0].plot(xs,d[:w,0],color="#1f77b4",lw=.7);axs[0].set_xlim(0,7);axs[0].set_xlabel("Days (first week)",fontsize=7);axs[0].set_ylabel("Flow (veh./5 min)",fontsize=7);axs[0].grid(alpha=.3);axs[0].tick_params(labelsize=6)
axs[0].set_title("(a) Raw series, sensor 0",fontsize=8)
for a_,b_ in ei: axs[1].plot(*pos[[a_,b_]].T,color="#B9BEDA",lw=.5,zorder=1)
cols=np.where(lab==big,"#1A9AA0","#E8830C");axs[1].scatter(pos[:,0],pos[:,1],s=8,c=cols,zorder=2,edgecolor="white",lw=.2);axs[1].axis("off")
axs[1].set_title(f"(b) Sensor graph: {N} nodes, {len(ei)} edges, {ncomp} components",fontsize=8)
axs[1].text(.5,-.02,"Teal: largest component (%d sensors); orange: the other %d. Layout is illustrative."%(sizes.max(),ncomp-1),transform=axs[1].transAxes,ha="center",va="top",fontsize=5.5)
vals=np.arange(0,deg.max()+1);axs[2].bar(vals,np.bincount(deg),color="#3b78e7",width=.4)
axs[2].set_xlabel("Degree",fontsize=7);axs[2].set_ylabel("Number of sensors",fontsize=7);axs[2].tick_params(labelsize=6);axs[2].set_title("(c) Degree distribution",fontsize=8)
plt.tight_layout();plt.savefig(str(OUT/"fig1_en.png"),dpi=220)
print(N,len(ei),ncomp,sorted(sizes,reverse=True),np.bincount(deg))
