"""CPU check (no retraining): puts every Configuration-1 and Configuration-2 number on the same
15-min horizon (mean of steps 1-3) and adds the weekly HA of DCRNN (Li et al., 2018) to Configuration 1.
Run from the repository root. Writes results/verification/horizon_check.json"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.npz")["data"][:,:,0].astype(float)
T,N = d.shape; SPW = 288*7

def met(p,y,mask):
    k = (y!=0) if mask else np.ones_like(y,bool)
    e = (p-y)[k]
    return dict(mae=round(float(np.abs(e).mean()),2), rmse=round(float(np.sqrt((e**2).mean())),2),
                mape=round(float((np.abs(e)/np.where(y[k]==0,1e-6,y[k])).mean()*100),2))

out={}
# ---------- Configuration 1 (notebook): interpolate zeros, 60/20/20, windows inside each split ----------
c=d.copy()
for n in range(N):
    s=c[:,n]; m=s==0
    if m.any() and not m.all():
        i=np.arange(T); s[m]=np.interp(i[m],i[~m],s[~m])
ntr=int(T*.6); nva=int(T*.2); nte0=ntr+nva
test=c[nte0:]; nw=len(test)-12-12+1
X=np.stack([test[t:t+12] for t in range(nw)]); Y=np.stack([test[t+12:t+12+3] for t in range(nw)])  # 3 steps
out["config1_n_windows"]=int(nw)
out["config1_window_HA_3steps"]=met(np.repeat(X.mean(1,keepdims=True),3,1),Y,False)
prof=np.zeros((SPW,N))
for s in range(SPW): prof[s]=c[np.arange(s,ntr,SPW)].mean(0)       # weekly profile, train only (interpolated)
P=np.stack([prof[(nte0+t+12+np.arange(3))%SPW] for t in range(nw)])
out["config1_weekly_HA_3steps"]=met(P,Y,False)
# ---------- Configuration 2 (protocol): zeros masked, 3,388 common anchors ----------
anc=np.arange(nte0,T-11)
Y2=np.stack([d[a:a+12] for a in anc])
S=np.load(ROOT/"predictions/staeformer_preds.npy").astype(float)
mu,sd=d[:ntr].mean(),d[:ntr].std()
Pd=(np.load(ROOT/"predictions/pdformer_preds.npy").astype(float)-mu)/sd
prof2=np.zeros((SPW,N))
for s in range(SPW):
    v=d[np.arange(s,ntr,SPW)]; k=v>0; prof2[s]=(v*k).sum(0)/np.maximum(k.sum(0),1)
W=np.stack([prof2[np.arange(a,a+12)%SPW] for a in anc]); X2=np.stack([d[a-12:a] for a in anc])
H=np.repeat(X2.mean(1,keepdims=True),12,1)
for name,p in [("staeformer",S),("pdformer_rescaled",Pd),("weekly_HA",W),("window_HA",H)]:
    out[f"config2_{name}_12steps"]=met(p,Y2,True)
    out[f"config2_{name}_first3steps"]=met(p[:,:3],Y2[:,:3],True)
    out[f"config2_{name}_step3_15min"]=met(p[:,2],Y2[:,2],True)
json.dump(out,open(Path(__file__).with_name("horizon_check.json"),"w"),indent=2)
print(json.dumps(out,indent=1))
