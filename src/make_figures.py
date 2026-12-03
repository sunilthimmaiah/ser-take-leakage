"""Rebuild Figures 1, 3, 4, 5 and 6 from saved outputs (Figure 2: fig_teo.py, needs audio).
Colab:  %cd /content/ser_rerun
        !python make_figures.py --root /content/drive/MyDrive/SER_rerun
Every input is a file written by rerun_ser.py, ssl_eval.py or leakage_summary.py.
Before drawing, the script re-derives the headline accuracies and stops if any differs.
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/content/drive/MyDrive/SER_rerun")
ap.add_argument("--out", default=None)
a = ap.parse_args()
R, L = a.root, f"{a.root}/leakage"
OUT = a.out or f"{L}/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11})
CL = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]


def need(p):
    hits = sorted(glob.glob(p))
    if not hits:
        sys.exit(f"Missing input: {p}")
    return hits


def save(name):
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()
    print("Wrote", f"{OUT}/{name}.png")


# ---------------- inputs ----------------
b = pd.read_csv(need(f"{R}/out_rav_emo_sub_take1/loso/oof_predictions.csv")[0])
s = pd.read_csv(need(f"{L}/sub_take1/loso/ssl_predictions.csv")[0])
d = pd.read_csv(need(f"{L}/sub_take1/loso/diag_folds.csv")[0])
lt = pd.read_csv(need(f"{L}/leakage_table.csv")[0])
cur = {k: need(f"{L}/sub_take1-5/{p}/runs/Proposed*/fold_*_curve.csv")
       for k, p in (("random", "dependent"), ("grouped", "item"))}

# ---------------- audit against the paper ----------------
acc = lambda x: round(100 * (x.y_true == x.y_pred).mean(), 2)
sp = s.groupby("fold").agg(speaker=("speaker", "first"), corpus=("corpus", "first"), n=("path", "size")).reset_index()
sp = sp.merge(d[["fold", "xgboost"]], on="fold")
checks = {"Bi-LSTM LOSO": (acc(b), 46.84), "XLS-R LOSO": (acc(s), 83.36),
          "XGBoost LOSO": (round((sp.xgboost * sp.n).sum() / sp.n.sum(), 2), 55.41)}
for k, (got, exp) in checks.items():
    print(f"{k}: {got} (paper {exp})")
    if abs(got - exp) > 0.01:
        sys.exit(f"AUDIT FAILED for {k}")
if not (b.groupby("fold").speaker.first().values == s.groupby("fold").speaker.first().values).all():
    sys.exit("AUDIT FAILED: fold to speaker mapping differs between Bi-LSTM and XLS-R")

# ---------------- Figure 1: workflow ----------------
fig,ax=plt.subplots(figsize=(17,7.6)); ax.set_xlim(0,100); ax.set_ylim(0,50); ax.axis('off')
def box(x,y,w,h,t,fc,ec,fs=10,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=0.8",fc=fc,ec=ec,lw=1.4))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.35)
def arr(x1,y1,x2,y2,c='#444'):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.5,mutation_scale=14))
G=('#f2f2f2','#7f7f7f'); P=('#fdf2e3','#c98a2b'); A=('#e3eef8','#2471a3'); B=('#fbe9e7','#c0392b'); C=('#efe9f6','#7d3c98'); E=('#e6f3e8','#1e8449')
# data + preprocessing
box(0.8,14,13.2,24,"Data\n\nRAVDESS (English, 24)\nEmoDB (German, 10)\nSUBESCO (Bangla, 20)\n\n54 speakers, 6 emotions\n5 take conditions\n(2,182 to 6,982 files)",*G,fs=10)
box(16.5,17,12.5,18,"Preprocessing\n\n16 kHz mono\n\nTEO endpoint\ndetection\n(0.003 / 0.0003)",*P,fs=10)
arr(14.3,26,16.2,26)
# fold assignment bar
box(33,43.2,51,5,"Fold assignment:  SD-random (10)  ·  SD-grouped (10)  ·  TI (5)  ·  SI-LOSO (54)\nInner validation uses the same grouping as the outer split",*E,fs=10)
ax.add_patch(Rectangle((32.2,1.2),52.6,40.6,fill=False,ls='--',ec='#666',lw=1.2))
ax.text(33.3,40.3,"Fitted on the training part of each fold only",fontsize=9.5,style='italic',color='#444')
arr(58.5,42.9,58.5,40.9,'#1e8449')
# branch A
ya,ha=29,8.5; xs=[33.5,41.8,50.1,58.4,66.7,75.0]; w=6.9
ta=["13 MFCC\n+ 13 Δ\n(26-d frames)","Standardise","Correlation\nfilter\n|r| > 0.90","PCA\n95% variance\n(23 comp.)","XGBoost-RFE\nkeep top 12","Bi-LSTM\n2 × 64 per dir.\n+ softmax"]
for i,(x,t) in enumerate(zip(xs,ta)):
    box(x,ya,w,ha,t,*A,fs=9.2,bold=(i==5))
    if i: arr(xs[i-1]+w+0.3,ya+ha/2,x-0.3,ya+ha/2)
ax.text(33.5,38.6,"(a) Proposed sequence model",fontsize=10,fontweight='bold',color=A[1])
# branch B
yb,hb=15.5,7.5
ax.text(33.5,24.4,"(b) Classical baselines",fontsize=10,fontweight='bold',color=B[1])
box(33.5,yb,15.5,hb,"Mean + SD of the\n26 frame features (52-d)",*B,fs=9.5)
box(53,yb,29,hb,"XGBoost  |  Logistic regression",*B,fs=9.5,bold=True)
arr(49.3,yb+hb/2,52.7,yb+hb/2)
# branch C
yc,hc=3,7.5
ax.text(33.5,11.4,"(c) Frozen self-supervised model",fontsize=10,fontweight='bold',color=C[1])
box(33.5,yc,13,hc,"XLS-R 300M\n(frozen, fp16)",*C,fs=9.5)
box(49.5,yc,13,hc,"Layer 12 of 24\nmean pooling\n(1,024-d)",*C,fs=9.5)
box(65,yc,17,hc,"Logistic regression\nC from {0.01, 0.1, 1}\nby grouped inner CV",*C,fs=9.5,bold=False)
arr(46.8,yc+hc/2,49.2,yc+hc/2); arr(62.8,yc+hc/2,64.7,yc+hc/2)
# from preprocessing to branches
for y in (ya+ha/2,yb+hb/2,yc+hc/2):
    ax.plot([29.3,31],[26,26],color='#444',lw=1.5)
ax.plot([31,31],[yc+hc/2,ya+ha/2],color='#444',lw=1.5)
for y in (ya+ha/2,yb+hb/2,yc+hc/2): arr(31,y,33.2,y)
# outputs
box(87,26,12.2,12,"Out-of-fold\npredictions\n(every file\ntested once)",*G,fs=10)
box(87,6,12.2,15,"Audit and metrics\n\nre-derive accuracy,\nmacro F1, kappa,\nfold mean ± SD,\n95% CI",*E,fs=9.6)
for y in (ya+ha/2,yb+hb/2,yc+hc/2):
    ax.plot([82.3,85.6],[y,y],color='#444',lw=1.5)
ax.plot([85.6,85.6],[yc+hc/2,ya+ha/2],color='#444',lw=1.5); arr(85.6,32,86.7,32)
arr(93.1,25.7,93.1,21.3)
save("fig1_workflow")

# ---------------- Figure 3: per-speaker LOSO ----------------
sp["XLS-R"] = s.assign(c=s.y_true == s.y_pred).groupby("fold").c.mean().values * 100
sp["Bi-LSTM"] = b.assign(c=b.y_true == b.y_pred).groupby("fold").c.mean().values * 100
sp = sp.rename(columns={"xgboost": "XGBoost"})
sp.to_csv(f"{OUT}/per_speaker_loso.csv", index=False)
models, corp = ["Bi-LSTM", "XGBoost", "XLS-R"], ["EmoDB", "RAVDESS", "SUBESCO"]
MC = {"Bi-LSTM": "#2471a3", "XGBoost": "#c0392b", "XLS-R": "#7d3c98"}
fig, ax = plt.subplots(figsize=(11, 5.2)); rng = np.random.default_rng(0)
for ci, c in enumerate(corp):
    g = sp[sp.corpus == c]
    for mi, m in enumerate(models):
        x = ci * 4 + mi
        ax.scatter(x + rng.uniform(-.22, .22, len(g)), g[m], s=26, color=MC[m], alpha=.55, edgecolor="none")
        ax.plot([x - .32, x + .32], [g[m].median()] * 2, color="k", lw=2.2)
    ax.text(ci * 4 + 1, 103, f"{c} ({len(g)} speakers)", ha="center", fontweight="bold")
ax.axhline(100 / 6, color="#888", ls=":", lw=1.2); ax.text(10.6, 100 / 6 + 1.2, "chance 16.7%", ha="right", fontsize=9, color="#555")
ax.set_xticks([ci * 4 + mi for ci in range(3) for mi in range(3)]); ax.set_xticklabels(models * 3, fontsize=9.5)
ax.set_ylabel("Accuracy on held-out speaker (%)"); ax.set_ylim(0, 108); ax.set_xlim(-.7, 10.7); ax.grid(alpha=.3, axis="y")
for v in (3, 7): ax.axvline(v, color="#ccc", lw=1)
save("fig3_per_speaker")

# ---------------- Figure 4: take leakage ----------------
T = [1, 2, 3, 5]
def series(col, proto):
    out = []
    for t in T:
        cond = "sub_take1" if t == 1 else f"sub_take1-{t}"
        r = lt[(lt.condition == cond) & (lt.protocol == proto)]
        out.append(float(r[col].iloc[0]) if len(r) and pd.notna(r[col].iloc[0]) else None)
    return out
C = {"r": "#c0392b", "g": "#2471a3", "l": "#1e8449", "t": "#7d3c98"}
P = {"r": "dependent", "g": "item", "l": "loso"}
LB = {"r": "SD-random (takes can leak)", "g": "SD-grouped (takes kept together)", "l": "SI-LOSO (unseen speaker)", "t": "TI (unseen sentence, 1 take)"}
MK = {"r": "o", "g": "s", "l": "^"}
fig, axs = plt.subplots(1, 4, figsize=(20, 5.6))
for i, (name, col) in enumerate((("XGBoost", "xgboost"), ("XLS-R", "xlsr"), ("Bi-LSTM", "bilstm"))):
    x = axs[i]
    for k in "rgl":
        ys = series(col, P[k]); xs = [t for t, y in zip(T, ys) if y is not None]
        if xs: x.plot(xs, [y for y in ys if y is not None], marker=MK[k], color=C[k], lw=2.5, ms=9, label=LB[k])
    tv = lt[(lt.condition == "sub_take1") & (lt.protocol == "sentence")][col]
    if len(tv) and pd.notna(tv.iloc[0]): x.scatter([1], [tv.iloc[0]], marker="D", color=C["t"], s=90, zorder=5, label=LB["t"])
    x.set_title(name, fontweight="bold", fontsize=14); x.set_xticks(T); x.set_ylim(38, 98)
    x.set_xlabel("SUBESCO takes per sentence"); x.grid(alpha=.3)
    if i == 0: x.set_ylabel("Pooled accuracy (%)"); x.legend(fontsize=9.5, loc="upper left", frameon=False)
x = axs[3]; names = ["Bi-LSTM", "XGBoost", "XLS-R"]; cols = ["bilstm", "xgboost", "xlsr"]
g = [100 - series(c, "item")[-1] for c in cols]; r = [100 - series(c, "dependent")[-1] for c in cols]
xi = np.arange(3); w = .38
x.bar(xi - w / 2, g, w, color=C["g"], label="SD-grouped"); x.bar(xi + w / 2, r, w, color=C["r"], label="SD-random")
for j in range(3): x.text(j + w / 2, r[j] + .5, f"-{round((g[j] - r[j]) / g[j] * 100)}%", ha="center", va="bottom", fontweight="bold")
x.set_xticks(xi); x.set_xticklabels(names); x.set_ylabel("Error rate (%), 5 takes"); x.grid(alpha=.3, axis="y")
x.set_title("Leakage halves the error", fontweight="bold", fontsize=14); x.legend(frameon=False, fontsize=10)
plt.tight_layout(); save("fig4_take_leakage")

# ---------------- Figure 5: early stopping ----------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8)); col = {"random": "#c0392b", "grouped": "#2471a3"}; best = {}
for k, files in cur.items():
    best[k] = []
    for f in files:
        c = pd.read_csv(f); i = c.val_loss.idxmin(); best[k].append(int(c.epoch[i]))
        axs[0].plot(c.epoch, c.val_loss, color=col[k], alpha=.45, lw=1.2)
        axs[0].scatter(c.epoch[i], c.val_loss[i], color=col[k], s=28, zorder=4, edgecolor="white", lw=.6)
        axs[1].plot(c.epoch, c.val_accuracy * 100, color=col[k], alpha=.45, lw=1.2)
axs[0].set(xlabel="Epoch", ylabel="Inner validation loss"); axs[0].set_title("Validation loss (dot = restored epoch)", fontweight="bold")
axs[1].set(xlabel="Epoch", ylabel="Inner validation accuracy (%)"); axs[1].set_title("Validation accuracy", fontweight="bold")
axs[0].legend(handles=[Line2D([0], [0], color=col[k], lw=2, label=f"SD-{k}: restored epoch {min(best[k])}–{max(best[k])}") for k in ("random", "grouped")], frameon=False, fontsize=10)
for x in axs: x.grid(alpha=.3)
plt.tight_layout(); save("fig5_early_stopping")
print("Restored epochs:", best)

# ---------------- Figure 6: confusion matrices ----------------
fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.2))
for x, (name, df) in zip(axs, ((f"Bi-LSTM ({acc(b):.2f}%)", b), (f"XLS-R ({acc(s):.2f}%)", s))):
    cm = pd.crosstab(df.y_true, df.y_pred).reindex(index=range(6), columns=range(6), fill_value=0).values
    p = cm / cm.sum(1, keepdims=True) * 100
    x.imshow(p, cmap="Blues", vmin=0, vmax=100)
    for i in range(6):
        for j in range(6):
            x.text(j, i, f"{p[i, j]:.1f}", ha="center", va="center", fontsize=9.5, color="white" if p[i, j] > 55 else "black")
    x.set_xticks(range(6)); x.set_yticks(range(6)); x.set_xticklabels(CL, rotation=35, ha="right"); x.set_yticklabels(CL)
    x.set(xlabel="Predicted", ylabel="True"); x.set_title(name, fontweight="bold")
plt.tight_layout(); save("fig6_confusion")
print("DONE. Figure 2 comes from fig_teo.py (needs the audio).")
