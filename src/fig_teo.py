"""Figure 2: TEO endpoint detection, one recording per corpus.
Usage (Colab, after Stages 3-5 have unzipped the audio):
  python fig_teo.py --manifest "$LEAK/sub_take1/manifest.csv" --out "$LEAK/figures"
"""
import argparse, os
import numpy as np, pandas as pd, librosa, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rerun_ser import teo_curve, teo_endpoints

SR, HI, LO = 16000, 0.003, 0.0003
WIN, HOP = int(SR * 0.025), int(SR * 0.010)

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--emotion", default="Happy")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

m = pd.read_csv(a.manifest).sort_values("path")
picks = [m[(m.corpus == c) & (m.emotion == a.emotion)].iloc[0] for c in ["RAVDESS", "EmoDB", "SUBESCO"]]

plt.rcParams.update({"font.size": 10.5})
fig, ax = plt.subplots(2, 3, figsize=(15, 5.6), gridspec_kw={"height_ratios": [1.3, 1]})
for j, r in enumerate(picks):
    y, _ = librosa.load(r.path, sr=SR, mono=True)
    fr = teo_curve(y, WIN, HOP)
    s, e = teo_endpoints(y, WIN, HOP, HI, LO, fr)
    t = np.arange(len(y)) / SR
    ax[0, j].plot(t, y, lw=0.5, color="#2471a3")
    ax[0, j].axvspan(s / SR, e / SR, color="#1e8449", alpha=0.15, label="retained")
    ax[0, j].set_title(f"{r.corpus}: {os.path.basename(r.path)}  (kept {100 * (e - s) / len(y):.0f}%)", fontsize=10.5, fontweight="bold")
    ax[0, j].set_xlim(0, t[-1]); ax[0, j].set_yticks([])
    tf = np.arange(len(fr)) * HOP / SR
    ax[1, j].semilogy(tf, np.maximum(fr, 1e-6), color="#444", lw=1)
    ax[1, j].axhline(HI, color="#c0392b", ls="--", lw=1.2, label="high 0.003")
    ax[1, j].axhline(LO, color="#c98a2b", ls=":", lw=1.4, label="low 0.0003")
    ax[1, j].axvspan(s / SR, e / SR, color="#1e8449", alpha=0.15)
    ax[1, j].set_xlim(0, t[-1]); ax[1, j].set_ylim(1e-6, 1.5); ax[1, j].set_xlabel("Time (s)")
    if j == 0:
        ax[1, j].set_ylabel("Scaled TEO"); ax[1, j].legend(frameon=False, fontsize=9, loc="upper right")
        ax[0, j].legend(frameon=False, fontsize=9, loc="upper right")
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(f"{a.out}/fig_teo.{ext}", dpi=300)
print("Wrote", f"{a.out}/fig_teo.png", [p.path for p in picks])
