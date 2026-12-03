"""Collects the leakage experiments into one table and one figure.
Usage: python leakage_summary.py --root /content/drive/MyDrive/SER_rerun/leakage --out leakage_table.csv"""
import argparse, glob, json, os
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="leakage_table.csv")
a = ap.parse_args()
rows = []
for d in sorted(glob.glob(f"{a.root}/*/")):
    cond = os.path.basename(d.rstrip("/"))
    for proto in ["dependent", "item", "sentence", "loso"]:
        r = dict(condition=cond, protocol=proto)
        ds, mj = f"{d}{proto}/diag_summary.json", f"{d}{proto}/metrics.json"
        if os.path.exists(ds):
            j = json.load(open(ds)); r.update(n=j["n"], logreg=round(j["logreg_pooled"], 2), xgboost=round(j["xgboost_pooled"], 2),
                                            **{f"xgb_{k}": round(v, 1) for k, v in j["xgboost_by_corpus"].items()})
        if os.path.exists(mj):
            m = json.load(open(mj)); r.update(bilstm=m["pooled_accuracy"], bilstm_n=m["n"])
        sj = f"{d}{proto}/ssl_summary.json"
        if os.path.exists(sj):
            j = json.load(open(sj)); r.update(xlsr=j["pooled_accuracy"], **{f"xlsr_{k}": v for k, v in j["by_corpus"].items()})
        if len(r) > 2:
            rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(a.out, index=False); print(t.to_string(index=False))
if len(t):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for proto, g in t.groupby("protocol"):
        ax.plot(g.condition, g.xgboost, marker="o", label=f"XGBoost, {proto}")
        if "bilstm" in g and g.bilstm.notna().any():
            ax.plot(g.condition, g.bilstm, marker="s", ls="--", label=f"Bi-LSTM, {proto}")
        if "xlsr" in g and g.xlsr.notna().any():
            ax.plot(g.condition, g.xlsr, marker="^", ls=":", label=f"XLS-R, {proto}")
    ax.set_ylabel("Pooled accuracy (%)"); ax.set_xlabel("Data condition"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    plt.xticks(rotation=20); fig.tight_layout(); fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=300)
    print("Wrote", a.out, "and", os.path.splitext(a.out)[0] + ".png")
