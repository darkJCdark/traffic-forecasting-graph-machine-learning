"""Poster figures (CPU only): A scale error + MAE per model, B observed vs predicted (sensor 0, 15 min),
C sensor graph (307 nodes, 340 edges, 12 components), D raw series (sensor 0, first week).
Run from the repository root (labels updated 1-dic-2026: «LSTTN reducido», «GCN simple», pasos 1–3, sin anotación de picos):  python results/verification/make_poster_figures.py
Output: results/verification/figures/poster_fig*.png  (Poppins is used if installed; otherwise the default font)."""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
OUT = Path(__file__).with_name("figures"); OUT.mkdir(exist_ok=True)
installed = {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({"font.family": "Poppins" if "Poppins" in installed else "DejaVu Sans", "font.size": 20, "axes.edgecolor": "#8a8fb0",
                     "axes.spines.top": False, "axes.spines.right": False})
R = Path(__file__).resolve().parents[2]
d = np.load(R/"external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.npz")["data"][:, :, 0].astype(float)
T = len(d); ntr, nte = int(.6*T), int(.8*T)
mu, sd = d[:ntr].mean(), d[:ntr].std()
anch = np.arange(nte, T-11)
Y = np.stack([d[a:a+12] for a in anch])
S = np.load(R/"predictions/staeformer_preds.npy").astype(float)
P = np.load(R/"predictions/pdformer_preds.npy").astype(float)
Pc = (P-mu)/sd
NAVY, ORG, MAG, TEAL = "#12105F", "#E8830C", "#C2368F", "#1A9AA0"
cm = 1/2.54
# --- Figura A: escala del error de PDFormer (41 x 11.5 cm) ---
n = 576; x = np.arange(n)/288
fig, (a1, a2) = plt.subplots(1, 2, figsize=(41*cm, 11.5*cm), gridspec_kw={"width_ratios": [1, 1.1], "wspace": .75})
a1.barh([1], [P.max()-P.min()], left=[P.min()], color=ORG, height=.55)
a1.barh([0], [d.max()], left=[0], color=TEAL, height=.55)
a1.set_yticks([0, 1]); a1.set_yticklabels(["Observado\n(serie)", "PDFormer\n(1.er intento)"])
a1.text(P.max(), 1.42, f"{P.min():,.0f} a {P.max():,.0f}".replace(",", "."), ha="right", color=ORG, fontsize=20, fontweight="bold")
a1.text(P.max(), .42, f"0 a {d.max():.0f}", ha="right", color=TEAL, fontsize=20, fontweight="bold")
a1.set_ylim(-.5, 1.9); a1.set_xlabel("Valores (vehículos)")
a1.set_xticks([0, 50000, 100000]); a1.set_xticklabels(["0", "50.000", "100.000"])
a1.set_title("Escala de las predicciones: factor ≈ 157", loc="left", fontsize=21, fontweight="bold", color=NAVY)
a1.grid(axis="x", alpha=.3)
g1=[("Promedio (ventana)",28.15,"#9AA0B8"),("GCN simple (2 capas)",29.70,"#9AA0B8"),("LSTTN reducido",18.04,TEAL)]
g2=[("Promedio semanal",26.08,"#9AA0B8"),("STAEformer",18.28,MAG),("PDFormer reescalado",18.32,ORG)]
ys=[8,7,6,3.6,2.6,1.6]; mods=g1+g2
a2.barh(ys,[m[1] for m in mods],color=[m[2] for m in mods],height=.7)
for y,m in zip(ys,mods): a2.text(m[1]+.4,y,f"{m[1]:.2f}".replace(".",","),va="center",fontsize=19,fontweight="bold",color=NAVY)
a2.set_yticks(ys); a2.set_yticklabels([m[0] for m in mods],fontsize=17)
a2.text(0,9.0,"Cuaderno · pasos 1–3 (5–15 min)",fontsize=17,style="italic",color="#555a80",va="center")
a2.text(0,4.75,"Protocolo congelado · 12 pasos",fontsize=17,style="italic",color="#555a80",va="center")
a2.axhline(5.0,color="#B9BEDA",lw=1.2,ls=":")
a2.set_ylim(.8,9.5)
a2.set_xlim(0,36); a2.set_xlabel("MAE (vehículos)")
a2.set_title("MAE por modelo", loc="left", fontsize=21, fontweight="bold", color=NAVY)
a2.grid(axis="x",alpha=.3)
fig.subplots_adjust(left=.13, right=.985, bottom=.22, top=.86)
fig.savefig(str(OUT / "poster_figA_escala.png"), dpi=220); plt.close(fig)
# --- Figura B: flujo real vs predicho (52 x 12.2 cm) ---
fig, ax = plt.subplots(figsize=(52*cm, 12.2*cm))
ax.plot(x, Y[:n, 2, 0], color=NAVY, lw=1.5, alpha=.9, label="Observado")
ax.plot(x, S[:n, 2, 0], color=MAG, lw=3.2, label="STAEformer")
ax.plot(x, Pc[:n, 2, 0], color=ORG, lw=2.6, ls=(0, (4, 2.2)), label="PDFormer (reescalado)")
ax.set_xlim(-.01, 2); ax.set_ylim(-35, 640); ax.set_yticks([0,100,200,300,400,500,600]); ax.set_xticks([0,.25,.5,.75,1,1.25,1.5,1.75,2]); ax.set_xticklabels(["0","0,25","0,5","0,75","1","1,25","1,5","1,75","2"]); ax.grid(alpha=.3)
ax.set_xlabel("Días del conjunto de prueba (paso 3 del horizonte = 15 min)"); ax.set_ylabel("Flujo (vehículos)")
ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=19, handlelength=2.6)
fig.subplots_adjust(left=.075, right=.995, bottom=.2, top=.97)
fig.savefig(str(OUT / "poster_figB_flujo.png"), dpi=220); plt.close(fig)
print("ok", Y.shape, S.shape, P.shape)

# --- Figura C: grafo, sub-redes (11.7 x 12 cm) ---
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
fig,ax=plt.subplots(figsize=(11.7*cm,12*cm))
for a,b in ei: ax.plot(*pos[[a,b]].T,color="#B9BEDA",lw=.8,zorder=1)
cols=np.where(lab==big,TEAL,ORG); ax.scatter(pos[:,0],pos[:,1],s=22,c=cols,zorder=2,edgecolor="white",lw=.4)
ax.axis("off"); ax.text(.5,-.01,f"Turquesa: mayor sub-red ({sizes.max()} sensores) · naranja: otras {ncomp-1}\nDisposición ilustrativa, no geográfica",transform=ax.transAxes,ha="center",va="top",fontsize=11,color="#555a80"); ax.set_title(f"{N} sensores · {ncomp} sub-redes",fontsize=20,fontweight="bold",color=NAVY)
fig.subplots_adjust(left=.02,right=.98,bottom=.1,top=.9); fig.savefig(str(OUT / "poster_figC_grafo.png"),dpi=220); plt.close(fig)
print("componentes",ncomp,"mayor",sizes.max(),"aristas",len(ei),"N",N)
# --- Figura D: serie cruda, una semana (20.6 x 12.2 cm) ---
w=2016; xs=np.arange(w)/288
fig,ax=plt.subplots(figsize=(20.6*cm,12.2*cm))
ax.plot(xs,d[:w,0],color=NAVY,lw=1.4); ax.set_xlim(0,7); ax.set_ylim(0,None); ax.grid(alpha=.3)
ax.set_xlabel("Días (primera semana)"); ax.set_ylabel("Flujo (vehículos / 5 min)")
ax.set_title("Un ciclo diario que se repite",loc="left",fontsize=21,fontweight="bold",color=NAVY)
fig.subplots_adjust(left=.14,right=.985,bottom=.2,top=.88); fig.savefig(str(OUT / "poster_figD_serie.png"),dpi=220); plt.close(fig)
