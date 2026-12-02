"""Regenerates the paper panels that come from repository artifacts (CPU only):
  fig2b_staeformer_training.png  <- logs/staeformer_train.log (loss: nn.HuberLoss, src/staeformer/__main__.py)
  fig3c_staeformer_sensor0.png   <- predictions/staeformer_preds.npy, first 250 test anchors, step t+1
Run from the repository root:  python results/verification/make_figures.py
"""
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("figures"); OUT.mkdir(exist_ok=True)

log = (ROOT / "logs/staeformer_train.log").read_text(encoding="utf-8", errors="ignore")
ep = [(int(e), float(t), float(v)) for e, t, v in
      re.findall(r"Epoch (\d+)\s+Train Loss = ([\d.]+) Val Loss = ([\d.]+)", log)]
e, tr, va = map(np.array, zip(*ep))
best = int(e[np.argmin(va)])
plt.figure(figsize=(8, 5))
plt.plot(e, tr, label="Train loss (Huber)", color="#1f77b4")
plt.plot(e, va, label="Validation loss (Huber)", color="#ff7f0e")
plt.axvline(best, color="gray", ls=":", lw=1, label=f"Best epoch {best}")
plt.title("Curva de aprendizaje - STAEformer (protocolo congelado)")
plt.xlabel("Época"); plt.ylabel("Pérdida Huber (vehículos)")
plt.legend(); plt.grid(True, ls="--", alpha=0.6); plt.tight_layout()
plt.savefig(OUT / "fig2b_staeformer_training.png", dpi=150); plt.close()

d = np.load(ROOT / "external/STD-MAE/datasets/raw_data/PEMS04/PEMS04.npz")["data"][:, :, 0].astype(float)
nte = int(0.8 * len(d))
S = np.load(ROOT / "predictions/staeformer_preds.npy")
n = 250
plt.figure(figsize=(12, 4))
plt.plot(d[nte:nte + n, 0], label="Flujo Real", color="black", lw=1.5)
plt.plot(S[:n, 0, 0], label="Predicción STAEformer", color="#7b2cbf", alpha=0.8, ls="--")
plt.title("Comparación Flujo Real vs Predicho (Test Set) - Sensor ID: 0")
plt.xlabel("Instantes de tiempo (Intervalos de 5 min)"); plt.ylabel("Flujo de tráfico (Vehículos)")
plt.legend(); plt.grid(True, ls=":", alpha=0.6); plt.tight_layout()
plt.savefig(OUT / "fig3c_staeformer_sensor0.png", dpi=150); plt.close()
print("best epoch", best, "epochs", int(e.max()))
