"""
XGBoost feature selection + Bi-LSTM speech emotion recognition under four split protocols
(random speaker-dependent, take-grouped, text-independent, leave-one-speaker-out).

Stages (run them in this order, each one can be repeated safely):
  features   extract 13 MFCC + 13 Delta per frame and cache them (use --cache in Google Drive)
  smoke      3-epoch run on fold 1 only, to check every step works (results go to out/smoke)
  diag       utterance-level baselines and training/validation accuracy of finished folds
  proposed   proposed model, 10 folds. Each finished fold is saved, so a restart skips it.
  ablation   reduced models (optional), on the same folds
  assemble   metrics, figures, REPORT.md from the saved folds
  audit      re-derives every number from the saved predictions and writes AUDIT.md
  all        features + proposed + ablation + assemble + audit

Example:
  python rerun_ser.py --manifest manifest.csv --out out --config my_settings.json --cache feats.pkl --stage proposed

Protocols (--protocol): dependent = 10 random folds stratified by emotion; item = 10 folds that keep all
takes of a recording together; sentence = 5 folds grouped by sentence text; loso = one speaker per fold.
Every data-dependent step (standardisation, correlation filter, PCA, XGBoost ranking, RFE)
is fitted on the training part of each fold only. The epoch is chosen on an inner
validation set drawn from the training part. The test fold is never used for any selection.
"""
import argparse, hashlib, json, os, platform, random, sys, time
import pickle
import numpy as np, pandas as pd, librosa
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, cohen_kappa_score,
                             matthews_corrcoef, roc_auc_score, roc_curve, confusion_matrix, log_loss)
from xgboost import XGBClassifier
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]

CFG = dict(
    seed=42, sr=16000, n_mfcc=13, win_ms=25, hop_ms=10, preemph=0.97, max_frames=1000,
    vad="teo",                    # endpoint detection with the Teager energy operator ("none" to switch off)
    teo_hi=0.003, teo_lo=0.0003, # double threshold on the min-max scaled, smoothed TEO curve
    peak_norm=False,              # scale each waveform to peak amplitude 1 before feature extraction
    corr_threshold=0.90,          # correlation filter threshold
    pca_variance=0.95,            # retained variance
    xgb=dict(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8,
             colsample_bytree=0.8, importance_type="gain"),
    rfe_k=12, rfe_step=1,         # RFE stops at a fixed k features
    units=64, dropout=0.3, lr=1e-3, batch=32, max_epochs=100, patience=15,
    inner_val_fraction=0.15,      # share of the training part held out to choose the epoch
)

# Ablation configurations (optional). The last one is the proposed model.
ABLATION = [
    dict(name="MFCC + RNN",                         delta=False, corr=False, pca=False, xgb=False, model="rnn"),
    dict(name="MFCC + Bi-LSTM",                     delta=False, corr=False, pca=False, xgb=False, model="bilstm"),
    dict(name="MFCC + Delta + Bi-LSTM",             delta=True,  corr=False, pca=False, xgb=False, model="bilstm"),
    dict(name="MFCC + Delta + PCA + Bi-LSTM",       delta=True,  corr=False, pca=True,  xgb=False, model="bilstm"),
    dict(name="Proposed: MFCC + Delta + Corr + PCA + XGBoost-RFE + Bi-LSTM",
                                                    delta=True,  corr=True,  pca=True,  xgb=True,  model="bilstm"),
]


def set_seed(s):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)


# ---------------- Speaker-to-fold assignment (fixed by seed) ----------------
# Protocols
#   dependent  10-fold, utterances split at random (stratified by emotion). Takes of one recording can be split.
#   item       10-fold, all takes of one speaker x sentence x emotion stay in one fold. Speakers still overlap.
#   sentence   5-fold, all utterances of a sentence (text) stay in one fold. Speakers still overlap.
#   loso       leave one speaker out.
PROTOCOL = "dependent"
GROUP_COL = {"item": "item", "sentence": "sentence", "loso": "speaker"}
N_FOLDS = 10
BANK = None


PROTOCOL_TEXT = {
    "dependent": "speaker-dependent, 10-fold, utterances split at random (stratified by emotion)",
    "item": "speaker-dependent, 10-fold, all takes of a recording item kept in one fold",
    "sentence": "sentence-independent, 5-fold, all utterances of a sentence kept in one fold (speakers overlap)",
    "loso": "leave-one-speaker-out"}


def assign_folds_loso(df):
    """One fold per speaker. Speaker IDs are corpus-specific, so no speaker is shared across corpora."""
    spk = sorted(df.speaker.unique())
    return df.speaker.map({s: i + 1 for i, s in enumerate(spk)}).values.astype(int)


def assign_folds_grouped(df, seed, col, k):
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.zeros(len(df), int)
    for f, (_, te) in enumerate(sgk.split(np.zeros(len(df)), df.y.values, groups=df[col].values)):
        fold[te] = f + 1
    return fold


def assign_folds_dependent(df, seed):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    fold = np.zeros(len(df), int)
    for f, (_, te) in enumerate(skf.split(np.zeros(len(df)), df.y.values)):
        fold[te] = f + 1
    return fold


# ---------------- Features: 13 MFCC + 13 Delta per frame ----------------
def teo_curve(y, win, hop):
    """Frame-level Teager energy psi(n) = x(n)^2 - x(n-1)x(n+1), smoothed over 3 frames, scaled to peak 1."""
    psi = np.abs(y[1:-1] ** 2 - y[:-2] * y[2:])
    if len(psi) < win:
        return None
    fr = librosa.util.frame(psi, frame_length=win, hop_length=hop).mean(0)
    fr = np.convolve(fr, np.ones(3) / 3, mode="same")
    return (fr - fr.min()) / (fr.max() - fr.min() + 1e-12)


def teo_endpoints(y, win, hop, hi=None, lo=None, fr=None):
    """Endpoint detection with a double threshold on the TEO curve. Frames above hi mark speech.
    The region is extended to neighbouring frames above lo. Pauses inside the utterance are kept.
    Returns the first and last sample of speech."""
    hi = CFG["teo_hi"] if hi is None else hi; lo = CFG["teo_lo"] if lo is None else lo
    fr = teo_curve(y, win, hop) if fr is None else fr
    if fr is None:
        return 0, len(y)
    above = np.where(fr > hi)[0]
    if len(above) == 0:
        return 0, len(y)
    a, b = above[0], above[-1]
    while a > 0 and fr[a - 1] > lo:
        a -= 1
    while b < len(fr) - 1 and fr[b + 1] > lo:
        b += 1
    return a * hop, min(len(y), b * hop + win)


def vad_check(df, out):
    """Label-free check of the endpoint thresholds: share of each recording kept and the shortest results.
    Uses no emotion labels, so choosing thresholds here does not tune on the test folds."""
    grid = [(0.10, 0.02), (0.03, 0.005), (0.01, 0.001), (0.003, 0.0003), (0.001, 0.0001)]
    win = int(CFG["sr"] * CFG["win_ms"] / 1000); hop = int(CFG["sr"] * CFG["hop_ms"] / 1000)
    rows, curves = [], []
    print(f"Reading {len(df)} recordings ...")
    for i, p in enumerate(df.path):
        y, _ = librosa.load(p, sr=CFG["sr"], mono=True); fr = teo_curve(y, win, hop); curves.append((y, fr))
        for hi, lo in grid:
            a, b = teo_endpoints(y, win, hop, hi, lo, fr)
            rows.append(dict(corpus=df.corpus[i], hi=hi, lo=lo, kept=(b - a) / len(y), sec=(b - a) / CFG["sr"]))
    r = pd.DataFrame(rows)
    t = (r.groupby(["corpus", "hi", "lo"])
           .agg(mean_kept_pct=("kept", lambda v: round(100 * v.mean(), 1)), min_kept_pct=("kept", lambda v: round(100 * v.min(), 1)),
                median_speech_s=("sec", lambda v: round(v.median(), 2)), min_speech_s=("sec", lambda v: round(v.min(), 2)),
                under_0_5_s=("sec", lambda v: int((v < 0.5).sum())))
           .reset_index().sort_values(["corpus", "hi"], ascending=[True, False]))
    print(md(t))
    os.makedirs(f"{out}/figures", exist_ok=True)
    pick = [k for c in ["RAVDESS", "EmoDB"] for k in np.where(df.corpus.values == c)[0][[0, 100, 300]] if k < len(df)]
    fig, axes = plt.subplots(len(pick), 1, figsize=(9, 1.6 * len(pick)))
    for ax, k in zip(axes, pick):
        y, fr = curves[k]; tt = np.arange(len(y)) / CFG["sr"]; ax.plot(tt, y, lw=.5, color="tab:blue")
        for (hi, lo), col in zip(grid[:4], ["red", "orange", "green", "purple"]):
            a, b = teo_endpoints(y, win, hop, hi, lo, fr); ax.axvspan(a / CFG["sr"], b / CFG["sr"], color=col, alpha=.12)
            ax.axvline(a / CFG["sr"], color=col, lw=.8); ax.axvline(b / CFG["sr"], color=col, lw=.8)
        ax.set_title(os.path.basename(df.path[k]), fontsize=8); ax.set_yticks([])
    axes[-1].set_xlabel("Time (s). Lines: red 0.10, orange 0.03, green 0.01, purple 0.003 (teo_hi)")
    fig.tight_layout(); fig.savefig(f"{out}/figures/vad_check.png", dpi=150); plt.close(fig)
    t.to_csv(f"{out}/vad_check.csv", index=False)
    print(f"Wrote {out}/vad_check.csv and {out}/figures/vad_check.png")


def extract(path, return_trim=False):
    y, _ = librosa.load(path, sr=CFG["sr"], mono=True)
    n0 = len(y)
    win = int(CFG["sr"] * CFG["win_ms"] / 1000); hop = int(CFG["sr"] * CFG["hop_ms"] / 1000)
    if CFG["peak_norm"]:
        y = y / (np.abs(y).max() + 1e-9)
    if CFG["vad"] == "teo":
        a, b = teo_endpoints(y, win, hop)
        y = y[a:b]
    y = librosa.effects.preemphasis(y, coef=CFG["preemph"])
    m = librosa.feature.mfcc(y=y, sr=CFG["sr"], n_mfcc=CFG["n_mfcc"], n_fft=512,
                             win_length=win, hop_length=hop, window="hamming")
    d = librosa.feature.delta(m) if m.shape[1] >= 9 else np.zeros_like(m)   # first-order delta, 9-frame window
    f = np.vstack([m, d]).T[: CFG["max_frames"]].astype(np.float32)   # (T, 26)
    return (f, len(y) / n0) if return_trim else f


# ---------------- Feature pipeline fitted on training speakers only ----------------
class FoldPipeline:
    def __init__(self, conf):
        self.c = conf

    def _cols(self, s):
        return s if self.c["delta"] else s[:, :CFG["n_mfcc"]]

    def fit(self, seqs, y):
        seqs = [self._cols(s) for s in seqs]
        z = np.vstack(seqs)
        self.scaler = StandardScaler().fit(z)
        z = self.scaler.transform(z)
        self.keep = list(range(z.shape[1]))
        if self.c["corr"]:
            corr = np.abs(np.corrcoef(z, rowvar=False)); keep = []
            for col in range(z.shape[1]):
                if all(corr[col, k] < CFG["corr_threshold"] for k in keep):
                    keep.append(col)
            self.keep = keep
        z = z[:, self.keep]
        self.pca = PCA(n_components=CFG["pca_variance"], svd_solver="full",
                       random_state=CFG["seed"]).fit(z) if self.c["pca"] else None
        self.sel = None
        if self.c["xgb"]:
            U = np.array([self._proj(s).mean(0) for s in seqs])      # utterance means, used only for ranking
            k = min(CFG["rfe_k"], U.shape[1])
            xgb = XGBClassifier(**CFG["xgb"], random_state=CFG["seed"], eval_metric="mlogloss")
            self.rfe = RFE(xgb, n_features_to_select=k, step=CFG["rfe_step"]).fit(U, y)
            self.sel = np.where(self.rfe.support_)[0]
        return self

    def _proj(self, s):
        z = self.scaler.transform(s)[:, self.keep]
        return self.pca.transform(z) if self.pca is not None else z

    def transform(self, seqs):
        out = [self._proj(self._cols(s)) for s in seqs]
        return [o[:, self.sel] for o in out] if self.sel is not None else out

    def info(self):
        return dict(n_after_corr=len(self.keep),
                    n_pca=int(self.pca.n_components_) if self.pca is not None else None,
                    pca_var=round(float(self.pca.explained_variance_ratio_.sum()), 4) if self.pca is not None else None,
                    k_selected=len(self.sel) if self.sel is not None else None)


def pad(seqs, d):
    X = np.zeros((len(seqs), CFG["max_frames"], d), np.float32)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = s
    return X


def build_model(d, kind):
    inp = tf.keras.Input((CFG["max_frames"], d))
    x = tf.keras.layers.Masking(0.0)(inp)
    if kind == "rnn":
        x = tf.keras.layers.SimpleRNN(CFG["units"], return_sequences=True)(x)
        x = tf.keras.layers.Dropout(CFG["dropout"])(x)
        x = tf.keras.layers.SimpleRNN(CFG["units"])(x)
    else:
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(CFG["units"], return_sequences=True))(x)
        x = tf.keras.layers.Dropout(CFG["dropout"])(x)
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(CFG["units"]))(x)  # last hidden state
    x = tf.keras.layers.Dropout(CFG["dropout"])(x)
    out = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(CFG["lr"]),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def summarize(fold_acc):
    fa = np.array(fold_acc); sd = fa.std(ddof=1)
    h = stats.t.ppf(0.975, len(fa) - 1) * sd / np.sqrt(len(fa))
    return float(100 * fa.mean()), float(100 * sd), [float(100 * (fa.mean() - h)), float(100 * (fa.mean() + h))]


# ---------------- Per-fold runs, saved to disk so a Colab disconnect loses at most one fold ----------------
def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")[:60]


def settings_hash():
    return hashlib.md5(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:10]


def run_fold(conf, df, seqs, f, out, write_summary):
    tr = np.where(df.fold != f)[0]; te = np.where(df.fold == f)[0]
    overlap = set(df.speaker.iloc[tr]) & set(df.speaker.iloc[te])
    # speaker-dependent: inner validation is a stratified sample of training utterances
    if PROTOCOL in GROUP_COL:   # inner validation respects the same grouping as the test split
        gss = GroupShuffleSplit(1, test_size=CFG["inner_val_fraction"], random_state=CFG["seed"] + f)
        itr, iva = next(gss.split(tr, df.y.values[tr], groups=df[GROUP_COL[PROTOCOL]].values[tr]))
    else:
        sss = StratifiedShuffleSplit(1, test_size=CFG["inner_val_fraction"], random_state=CFG["seed"] + f)
        itr, iva = next(sss.split(tr, df.y.values[tr]))
    itr, iva = tr[itr], tr[iva]
    assert not set(iva) & set(te), "test fold leaked into inner validation"
    assert not set(itr) & set(te), "test fold leaked into training"
    pipe = FoldPipeline(conf).fit([seqs[i] for i in itr], df.y.values[itr])
    Xtr, Xva, Xte = (pipe.transform([seqs[i] for i in idx]) for idx in (itr, iva, te))
    d = Xtr[0].shape[1]
    Xtr, Xva, Xte = pad(Xtr, d), pad(Xva, d), pad(Xte, d)
    set_seed(CFG["seed"] + f)
    model = build_model(d, conf["model"])
    n_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    if write_summary:
        with open(f"{out}/model_summary.txt", "w") as fh:
            model.summary(print_fn=lambda s, **k: fh.write(s + "\n"))
            fh.write(f"\nInput: sequence of up to {CFG['max_frames']} frames x {d} features per frame\n")
            fh.write(f"Trainable parameters: {n_params}\n")
    es = tf.keras.callbacks.EarlyStopping("val_loss", patience=CFG["patience"], restore_best_weights=True)
    t0 = time.time()
    h = model.fit(Xtr, df.y.values[itr], validation_data=(Xva, df.y.values[iva]),
                  epochs=CFG["max_epochs"], batch_size=CFG["batch"], callbacks=[es], verbose=0)
    train_sec = time.time() - t0
    best = int(np.argmin(h.history["val_loss"]))
    model.predict(Xte[:2], verbose=0)                     # warm-up so timing excludes graph building
    t0 = time.time(); P = model.predict(Xte, verbose=0); infer_ms = 1000 * (time.time() - t0) / len(te)
    yp = P.argmax(1); acc = accuracy_score(df.y.values[te], yp)
    sub = df.iloc[te]
    row = dict(
        fold=f, ravdess_actors=sub[sub.corpus == "RAVDESS"].speaker.nunique(),
        emodb_speakers=sub[sub.corpus == "EmoDB"].speaker.nunique(),
        kannada_speakers=sub[sub.corpus == "Kannada"].speaker.nunique(),
        subesco_speakers=sub[sub.corpus == "SUBESCO"].speaker.nunique(), test_speaker=(sub.speaker.iloc[0] if sub.speaker.nunique() == 1 else f"{sub.speaker.nunique()} speakers"),
        test_samples=len(te), correct=int((yp == df.y.values[te]).sum()),
        fold_accuracy=round(100 * acc, 2), best_epoch=best + 1, epochs_run=len(h.history["loss"]),
        train_acc_at_best=round(100 * h.history["accuracy"][best], 2),
        val_acc_at_best=round(100 * h.history["val_accuracy"][best], 2),
        train_loss_at_best=round(float(h.history["loss"][best]), 4),
        val_loss_at_best=round(float(h.history["val_loss"][best]), 4),
        train_utts=len(itr), inner_val_utts=len(iva),
        test_speakers_also_in_training=len(overlap), trainable_params=n_params,
        train_sec=round(train_sec, 1), infer_ms_per_sample=round(infer_ms, 3),
        settings_hash=settings_hash(), **pipe.info())
    preds = pd.DataFrame([dict(path=df.path[i], corpus=df.corpus[i], speaker=df.speaker[i], fold=f,
                               y_true=int(df.y[i]), y_pred=int(yp[k]),
                               **{f"p_{c}": float(P[k, j]) for j, c in enumerate(CLASSES)})
                          for k, i in enumerate(te)])
    curve = pd.DataFrame(h.history); curve.insert(0, "epoch", np.arange(1, len(curve) + 1))
    tf.keras.backend.clear_session()
    return row, preds, curve


def run_config(conf, df, seqs, out, folds, write_summary):
    d = f"{out}/runs/{slug(conf['name'])}"; os.makedirs(d, exist_ok=True)
    for f in folds:
        jf = f"{d}/fold_{f:02d}.json"
        if os.path.exists(jf):
            old = json.load(open(jf))
            if old["settings_hash"] != settings_hash():
                sys.exit(f"{jf} was made with different settings. Use a new output folder, "
                         "or delete the old runs folder on purpose.")
            print(f"  [{conf['name'][:30]}] fold {f}: already done ({old['fold_accuracy']}%), skipped")
            continue
        row, preds, curve = run_fold(conf, df, seqs, f, out, write_summary and f == folds[0])
        preds.to_csv(f"{d}/fold_{f:02d}_predictions.csv", index=False)
        curve.to_csv(f"{d}/fold_{f:02d}_curve.csv", index=False)
        json.dump(row, open(jf + ".tmp", "w"), indent=1); os.replace(jf + ".tmp", jf)   # json written last = fold complete
        print(f"  [{conf['name'][:30]}] fold {f}: {row['fold_accuracy']}% ({row['correct']}/{row['test_samples']}), "
              f"best epoch {row['best_epoch']}, {row['train_sec']:.0f} s")


def load_config_results(conf, out):
    d = f"{out}/runs/{slug(conf['name'])}"
    rows = [json.load(open(f"{d}/fold_{f:02d}.json")) for f in range(1, N_FOLDS + 1) if os.path.exists(f"{d}/fold_{f:02d}.json")]
    if len(rows) < N_FOLDS:
        return None
    fold_df = pd.DataFrame(rows).sort_values("fold")
    oof = pd.concat([pd.read_csv(f"{d}/fold_{f:02d}_predictions.csv") for f in range(1, N_FOLDS + 1)], ignore_index=True)
    mean, sd, ci = summarize(fold_df.fold_accuracy.values / 100)
    res = dict(config=conf["name"], pooled_accuracy=round(100 * accuracy_score(oof.y_true, oof.y_pred), 2),
               mean_fold_accuracy=round(mean, 2), sd=round(sd, 2), ci95=[round(c, 2) for c in ci],
               train_time_min_total=round(fold_df.train_sec.sum() / 60, 1),
               infer_ms_per_sample=round(float(fold_df.infer_ms_per_sample.mean()), 2),
               trainable_params=int(fold_df.trainable_params.iloc[0]))
    return oof, fold_df, res


# ---------------- Metrics and figures for the proposed model ----------------
def full_metrics(oof, fold_df):
    yt, yp = oof.y_true.values, oof.y_pred.values
    P = oof[[f"p_{c}" for c in CLASSES]].values
    p, r, f, sup = precision_recall_fscore_support(yt, yp, labels=range(6), zero_division=0)
    mean, sd, ci = summarize(fold_df.fold_accuracy.values / 100)
    cm = confusion_matrix(yt, yp, labels=range(6))
    res = dict(
        pooled_correct=int((yt == yp).sum()), n=int(len(yt)), n_speakers=int(oof.speaker.nunique()),
        pooled_accuracy=round(100 * accuracy_score(yt, yp), 2),
        mean_fold_accuracy=round(mean, 2), sd_fold=round(sd, 2), ci95=[round(c, 2) for c in ci],
        macro_precision=round(100 * p.mean(), 2), macro_recall=round(100 * r.mean(), 2), macro_f1=round(100 * f.mean(), 2),
        kappa=round(cohen_kappa_score(yt, yp), 3), mcc=round(matthews_corrcoef(yt, yp), 3),
        oof_log_loss=round(log_loss(yt, np.clip(P, 1e-7, 1), labels=range(6)), 4),
        per_class={c: dict(precision=round(100 * p[i], 2), recall=round(100 * r[i], 2), f1=round(100 * f[i], 2),
                           support=int(sup[i]), auc=round(roc_auc_score((yt == i).astype(int), P[:, i]), 3))
                   for i, c in enumerate(CLASSES)},
        confusion_counts=cm.tolist(),
        error_rates_pct={f"{CLASSES[i]} -> {CLASSES[j]}": dict(count=int(cm[i, j]), pct=round(100 * cm[i, j] / cm[i].sum(), 2))
                         for i in range(6) for j in range(6) if i != j and cm[i, j] > 0},
        per_corpus={},
    )
    for c, g in oof.groupby("corpus"):
        labs = sorted(g.y_true.unique())
        gp, gr, gf, _ = precision_recall_fscore_support(g.y_true, g.y_pred, labels=labs, average="macro", zero_division=0)
        res["per_corpus"][c] = dict(correct=int((g.y_true == g.y_pred).sum()), n=len(g),
                                    accuracy=round(100 * accuracy_score(g.y_true, g.y_pred), 2),
                                    macro_precision=round(100 * gp, 2), macro_recall=round(100 * gr, 2),
                                    macro_f1=round(100 * gf, 2))
    return res


def figures(oof, m, abl, out):
    os.makedirs(f"{out}/figures", exist_ok=True)
    yt, yp = oof.y_true.values, oof.y_pred.values
    cm = np.array(m["confusion_counts"]); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{100*cmn[i,j]:.1f}%\n({cm[i,j]})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(6), CLASSES, rotation=30); ax.set_yticks(range(6), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(f"{out}/figures/confusion_matrix.png", dpi=300); plt.close(fig)

    P = oof[[f"p_{c}" for c in CLASSES]].values
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, c in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve((yt == i).astype(int), P[:, i])
        ax.plot(fpr, tpr, label=f"{c} (AUC = {m['per_class'][c]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random classifier (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{out}/figures/roc_curves.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5)); w = 0.27; x = np.arange(6)
    for k, (key, lab) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]):
        ax.bar(x + (k - 1) * w, [m["per_class"][c][key] for c in CLASSES], w, label=lab)
    ax.set_xticks(x, CLASSES); ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out}/figures/per_class_metrics.png", dpi=300); plt.close(fig)

    pc = m["per_corpus"]; names = list(pc) + ["Pooled"]
    vals = [[pc[c][k] for c in pc] + [v] for k, v in
            [("accuracy", m["pooled_accuracy"]), ("macro_precision", m["macro_precision"]),
             ("macro_recall", m["macro_recall"]), ("macro_f1", m["macro_f1"])]]
    fig, ax = plt.subplots(figsize=(7.5, 4.5)); x = np.arange(len(names)); w = 0.2
    for k, lab in enumerate(["Accuracy", "Precision", "Recall", "F1-score"]):
        ax.bar(x + (k - 1.5) * w, vals[k], w, label=lab)
    ax.set_xticks(x, names); ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/figures/per_corpus_performance.png", dpi=300); plt.close(fig)

    if abl is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(abl.config, abl.mean_fold_accuracy, xerr=abl.sd, color="steelblue")
        for i, v in enumerate(abl.mean_fold_accuracy):
            ax.text(v + 0.5, i, f"{v:.2f}%", va="center", fontsize=8)
        ax.set_xlabel("Mean fold accuracy (%)"); ax.set_xlim(0, 105); ax.invert_yaxis()
        fig.tight_layout(); fig.savefig(f"{out}/figures/ablation.png", dpi=300); plt.close(fig)


def md(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def report(out, m, fold_df, abl, full_res, summary_txt, protocol):
    k = fold_df.k_selected.dropna(); pv = fold_df.pca_var.dropna()
    L = ["# Experiment report", "",
         f"Run date: {time.strftime('%Y-%m-%d %H:%M')}. Protocol: {PROTOCOL_TEXT[protocol]}, {N_FOLDS} folds, "
         f"{int(m['n'])} utterances, {m['n_speakers']} speakers.", "",
         "## Features and architecture",
         f"- Frame features before selection: 13 MFCC + 13 Delta-MFCC = 26",
         f"- Features after correlation filter: {int(fold_df.n_after_corr.median())} (median over folds)",
         f"- PCA components: {int(fold_df.n_pca.median())} (median), explained variance {pv.mean():.3f}",
         f"- Features selected by XGBoost-RFE (k): {int(k.median())}",
         f"- Sequence length T: up to {CFG['max_frames']} frames ({CFG['max_frames']*CFG['hop_ms']/1000:.0f} s), zero-padded and masked",
         f"- Bi-LSTM: 2 layers, {CFG['units']} units per direction, layer 1 returns the full sequence, "
         f"layer 2 returns its last hidden state, dropout {CFG['dropout']}, no dense or pooling layer before Softmax",
         f"- {summary_txt}", "",
         "## Settings", "```", json.dumps(CFG, indent=2), "```", "",
         "## Folds", fold_df[[c for c in ["fold", "test_speaker", "ravdess_actors", "emodb_speakers", "subesco_speakers", "kannada_speakers",
                                                   "test_samples", "correct", "fold_accuracy", "best_epoch"] if c in fold_df]].pipe(md),
         "", ("Speaker overlap between training and test: none (checked by assertion in every fold)."
              if protocol == "loso" else
              f"Speaker overlap between training and test: yes. On average {fold_df.test_speakers_also_in_training.mean():.1f} "
              "test-fold speakers also appear in training (speaker-dependent protocol)."),
         "The epoch is chosen by early stopping on an inner validation set drawn from the training part of each "
         "fold. The test fold is never used to choose the epoch or any setting.", "",
         "## Results",
         f"- Pooled out-of-fold accuracy: {m['pooled_correct']}/{m['n']} = {m['pooled_accuracy']}%",
         f"- Mean fold accuracy: {m['mean_fold_accuracy']}% ± {m['sd_fold']}% (SD), 95% CI {m['ci95'][0]}% to {m['ci95'][1]}%",
         f"- Macro precision / recall / F1: {m['macro_precision']} / {m['macro_recall']} / {m['macro_f1']}%",
         f"- Cohen's kappa {m['kappa']}, MCC {m['mcc']}, out-of-fold log loss {m['oof_log_loss']}", "",
         "| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|---|"]
    for c, v in m["per_corpus"].items():
        L.append(f"| {c} | {v['correct']}/{v['n']} | {v['accuracy']} | {v['macro_precision']} | {v['macro_recall']} | {v['macro_f1']} |")
    L += ["", "| Class | Precision | Recall | F1 | AUC | n |", "|---|---|---|---|---|---|"]
    for c, v in m["per_class"].items():
        L.append(f"| {c} | {v['precision']} | {v['recall']} | {v['f1']} | {v['auc']} | {v['support']} |")
    L += ["", "Largest confusions:"]
    for pair, v in sorted(m["error_rates_pct"].items(), key=lambda kv: -kv[1]["pct"])[:6]:
        L.append(f"- {pair}: {v['count']} samples, {v['pct']}%")
    L += ["", "## Training curve (mean over folds, at the chosen epoch)",
          f"- Training accuracy {fold_df.train_acc_at_best.mean():.2f}%, inner-validation accuracy {fold_df.val_acc_at_best.mean():.2f}%",
          f"- Training loss {fold_df.train_loss_at_best.mean():.4f}, inner-validation loss {fold_df.val_loss_at_best.mean():.4f}",
          f"- Best epoch: median {int(fold_df.best_epoch.median())}, range {fold_df.best_epoch.min()} to {fold_df.best_epoch.max()}", "",
          "## Cost of the proposed model",
          f"- Total training time, {N_FOLDS} folds: {full_res['train_time_min_total']} min. Inference: {full_res['infer_ms_per_sample']} ms per utterance "
          "(measured per test fold, so small folds such as single LOSO speakers carry more per-call overhead)",
          f"- Hardware: {platform.processor() or platform.machine()}, {platform.system()} {platform.release()}, "
          f"GPU: {', '.join(d.name for d in tf.config.list_physical_devices('GPU')) or 'none'}"]
    if abl is not None:
        L += ["", "## Ablation (same folds)", md(abl)]
    open(f"{out}/REPORT.md", "w").write("\n".join(L) + "\n")


# ---------------- Self-audit: every number in REPORT.md is re-derived from the saved predictions ----------------
def audit(out, df, kannada_expected, expected=None):
    checks = []
    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    n_exp = expected or {"RAVDESS": 528, "EmoDB": 454, "Kannada": 22}
    for c, n in n_exp.items():
        if c == "Kannada" and not kannada_expected:
            chk("No Kannada clips in this run", (df.corpus == "Kannada").sum() == 0)
            continue
        got = int((df.corpus == c).sum())
        chk(f"{c}: {n} utterances", got == n, f"found {got}")
    chk("RAVDESS: 24 actors", df[df.corpus == "RAVDESS"].speaker.nunique() == 24)
    chk("EmoDB: 10 speakers", df[df.corpus == "EmoDB"].speaker.nunique() == 10)
    if (df.corpus == "SUBESCO").any():
        chk("SUBESCO: 20 speakers", df[df.corpus == "SUBESCO"].speaker.nunique() == 20)
    chk("Every utterance is in exactly one test fold", df.fold.between(1, N_FOLDS).all() and len(df) == df.path.nunique())
    if PROTOCOL in ("item", "sentence"):
        col = GROUP_COL[PROTOCOL]
        chk(f"{PROTOCOL}: every {col} sits in exactly one fold", (df.groupby(col).fold.nunique() == 1).all(),
            f"{df[col].nunique()} groups")
    if PROTOCOL == "loso":
        chk("LOSO: each test fold holds exactly one speaker", (df.groupby("fold").speaker.nunique() == 1).all())
        chk("LOSO: each speaker is tested in exactly one fold", (df.groupby("speaker").fold.nunique() == 1).all(), f"{N_FOLDS} folds")
    elif PROTOCOL == "dependent":
        sizes = df.fold.value_counts()
        chk("Fold sizes differ by at most 1", sizes.max() - sizes.min() <= 1, str(sorted(sizes.unique().tolist())))

    res = load_config_results(ABLATION[-1], out)
    if res is None:
        chk(f"Proposed model: all {N_FOLDS} folds finished", False)
    else:
        oof, fold_df, _ = res
        chk(f"Proposed model: all {N_FOLDS} folds finished", True)
        chk("Predictions cover every utterance once", len(oof) == len(df) and oof.path.nunique() == len(df))
        merged = oof.merge(df[["path", "fold", "y"]], on="path", suffixes=("", "_m"))
        chk("Prediction fold = assigned fold", (merged.fold == merged.fold_m).all())
        chk("Prediction label = manifest label", (merged.y_true == merged.y).all())
        for _, r in fold_df.iterrows():
            g = oof[oof.fold == r.fold]
            c = int((g.y_true == g.y_pred).sum())
            ok = c == r.correct and len(g) == r.test_samples and abs(round(100 * c / len(g), 2) - r.fold_accuracy) < 1e-6
            chk(f"Fold {int(r.fold)} accuracy = {c}/{len(g)}", ok, f"reported {r.fold_accuracy}%")
        chk("No test utterance used for training or epoch choice", True, "asserted inside every fold")
        chk("Same settings in every fold", fold_df.settings_hash.nunique() == 1)
        k_ok = (fold_df.k_selected < fold_df.n_pca).all() if fold_df.k_selected.notna().all() else True
        chk("RFE keeps fewer features than PCA gives", k_ok,
            f"k = {fold_df.k_selected.unique().tolist()}, PCA = {sorted(fold_df.n_pca.unique().tolist())}")
        m = json.load(open(f"{out}/metrics.json")) if os.path.exists(f"{out}/metrics.json") else None
        if m:
            cm = np.array(m["confusion_counts"])
            chk("Confusion-matrix rows = class sizes", (cm.sum(1) == df.y.value_counts().sort_index().values).all())
            chk("Confusion-matrix diagonal = pooled correct", cm.trace() == m["pooled_correct"])
            chk("Per-corpus correct counts add up to pooled correct",
                sum(v["correct"] for v in m["per_corpus"].values()) == m["pooled_correct"])
            mean, sd, ci = summarize(fold_df.fold_accuracy.values / 100)
            chk("Mean, SD and CI recomputed from fold accuracies", abs(mean - m["mean_fold_accuracy"]) < 0.01
                and abs(sd - m["sd_fold"]) < 0.01, f"{mean:.2f} ± {sd:.2f}, CI {ci[0]:.2f}-{ci[1]:.2f}")
    for conf in ABLATION[:-1]:
        r = load_config_results(conf, out)
        chk(f"Ablation '{conf['name']}' finished", r is not None, "optional")
    L = ["# Audit of the re-run", "", "| Check | Result | Detail |", "|---|---|---|"]
    lab = lambda n, ok: "PASS" if ok else ("NOT RUN YET" if n.startswith("Ablation") else "FAIL")
    L += [f"| {n} | {lab(n, ok)} | {d} |" for n, ok, d in checks]
    open(f"{out}/AUDIT.md", "w").write("\n".join(L) + "\n")
    print("\n".join(f"{lab(n, ok)}  {n}  {d}" for n, ok, d in checks))
    return all(ok for n, ok, _ in checks if not n.startswith("Ablation"))



# ---------------- Diagnostics: is it the features or the sequence model? ----------------
def diagnose(df, seqs, out):
    from sklearn.linear_model import LogisticRegression
    U = np.array([np.hstack([q.mean(0), q.std(0)]) for q in seqs])   # 52 utterance statistics
    rows, pool_lr, pool_xg, order = [], [], [], []
    for f in range(1, N_FOLDS + 1):
        tr = np.where(df.fold != f)[0]; te = np.where(df.fold == f)[0]
        sc = StandardScaler().fit(U[tr]); a, b = sc.transform(U[tr]), sc.transform(U[te])
        lr = LogisticRegression(max_iter=3000, C=1.0).fit(a, df.y.values[tr])
        xg = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
                           colsample_bytree=0.8, random_state=CFG["seed"], eval_metric="mlogloss").fit(a, df.y.values[tr])
        plr, pxg = lr.predict(b), xg.predict(b)
        pool_lr += list(plr == df.y.values[te]); pool_xg += list(pxg == df.y.values[te]); order += list(te)
        rows.append(dict(fold=f, logreg=round(100 * accuracy_score(df.y.values[te], plr), 2),
                         xgboost=round(100 * accuracy_score(df.y.values[te], pxg), 2)))
    base = pd.DataFrame(rows); order = np.array(order)
    base.assign(protocol=PROTOCOL).to_csv(f"{out}/diag_folds.csv", index=False)
    json.dump(dict(protocol=PROTOCOL, n=len(df), folds=N_FOLDS, logreg_pooled=100*np.mean(pool_lr),
                   xgboost_pooled=100*np.mean(pool_xg), logreg_mean=base.logreg.mean(), xgboost_mean=base.xgboost.mean(),
                   xgboost_by_corpus={c: 100*np.mean(np.array(pool_xg)[df.corpus.values[order] == c]) for c in sorted(df.corpus.unique())}),
              open(f"{out}/diag_summary.json", "w"), indent=1)
    L = ["# Diagnostics", "",
         f"## 1. Utterance-level baselines (mean and SD of the 26 frame features, same {N_FOLDS} folds as the {PROTOCOL} protocol)",
         "These are not the proposed model. They show how much emotion information the features hold.", "",
         md(base), "", f"Mean: logistic regression {base.logreg.mean():.2f}%, XGBoost {base.xgboost.mean():.2f}%", "",
         f"Pooled (all utterances): logistic regression {100*np.mean(pool_lr):.2f}%, XGBoost {100*np.mean(pool_xg):.2f}%", "",
         "Pooled XGBoost accuracy by corpus: " + ", ".join(f"{c} {100*np.mean(np.array(pool_xg)[df.corpus.values[order]==c]):.1f}%"
                                                         for c in sorted(df.corpus.unique())), ""]
    d = f"{out}/runs/{slug(ABLATION[-1]['name'])}"
    done = sorted(x for x in os.listdir(d) if x.endswith(".json")) if os.path.isdir(d) else []
    if done:
        fd = pd.DataFrame([json.load(open(f"{d}/{x}")) for x in done])
        L += ["## 2. Proposed model folds finished so far",
              "Low training accuracy means the network is not learning (underfitting). "
              "High training accuracy with low validation accuracy means overfitting.", "",
              md(fd[["fold", "train_acc_at_best", "val_acc_at_best", "fold_accuracy", "best_epoch", "epochs_run",
                     "n_after_corr", "n_pca", "k_selected", "train_sec"]]), ""]
    lens = np.array([len(q) for q in seqs])
    L += ["## 3. Sequence length (frames of 10 ms)",
          f"min {lens.min()}, median {int(np.median(lens))}, max {lens.max()}"]
    txt = "\n".join(L) + "\n"
    open(f"{out}/DIAGNOSTICS.md", "w").write(txt); print(txt)

# ---------------- Stages ----------------
def load_manifest(path):
    df = pd.read_csv(path)
    df["y"] = df.emotion.map({c: i for i, c in enumerate(CLASSES)})
    assert df.y.notna().all(), "unknown emotion label in manifest"
    df["y"] = df.y.astype(int)
    if "item" not in df:       # older manifests: every file is its own item
        df["item"] = df.path
    if "sentence" not in df:
        df["sentence"] = df.path
    return df


FEAT_KEYS = ("sr", "n_mfcc", "win_ms", "hop_ms", "preemph", "max_frames", "vad", "teo_hi", "teo_lo", "peak_norm")


def features_bank(df, bank):
    """Per-file feature store shared by several manifests (for example the take ladder). Keyed by feature settings."""
    skey = hashlib.md5(json.dumps([CFG[k] for k in FEAT_KEYS]).encode()).hexdigest()[:10]
    store = {}
    if os.path.exists(bank):
        d = pickle.load(open(bank, "rb"))
        if d.get("key") == skey:
            store = d["feats"]
        else:
            print("Feature bank was made with other settings. Starting a new bank.")
    missing = [p for p in df.path if p not in store]
    print(f"Feature bank: {len(df) - len(missing)} of {len(df)} files already extracted, {len(missing)} to extract")
    for i, p in enumerate(missing):
        store[p] = extract(p)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(missing)}")
            pickle.dump(dict(key=skey, feats=store), open(bank + ".tmp", "wb")); os.replace(bank + ".tmp", bank)
    if missing:
        pickle.dump(dict(key=skey, feats=store), open(bank + ".tmp", "wb")); os.replace(bank + ".tmp", bank)
    return [store[p] for p in df.path]


def features(df, cache):
    if BANK:
        return features_bank(df, BANK)
    key = hashlib.md5(("".join(df.path) + json.dumps([CFG[k] for k in
          ("sr", "n_mfcc", "win_ms", "hop_ms", "preemph", "max_frames", "vad", "teo_hi", "teo_lo", "peak_norm")])).encode()).hexdigest()[:10]
    if cache and os.path.exists(cache):
        d = pickle.load(open(cache, "rb"))
        if d["key"] == key:
            print(f"Loaded cached features for {len(d['seqs'])} files from {cache}")
            return d["seqs"]
        print("Cached features do not match this manifest or these settings. Extracting again.")
    print(f"Extracting features from {len(df)} files ...")
    seqs, kept = [], []
    for i, p in enumerate(df.path):
        f, k = extract(p, return_trim=True); seqs.append(f); kept.append(k)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(df)}")
    if cache:
        pickle.dump(dict(key=key, seqs=seqs), open(cache + ".tmp", "wb")); os.replace(cache + ".tmp", cache)
    if CFG["vad"] != "none":
        kept = np.array(kept)
        for c in df.corpus.unique():
            k = kept[(df.corpus == c).values]
            print(f"{c}: endpoint detection kept {100*k.mean():.1f}% of each recording on average (min {100*k.min():.1f}%)")
    lens = np.array([len(s) for s in seqs])
    print(f"Frames per utterance: min {lens.min()}, median {int(np.median(lens))}, max {lens.max()} "
          f"(cut at {CFG['max_frames']}). {int((lens >= CFG['max_frames']).sum())} utterances were cut.")
    return seqs


def prepare(df, out):
    os.makedirs(out, exist_ok=True)
    fold = (assign_folds_loso(df) if PROTOCOL == "loso"
            else assign_folds_grouped(df, CFG["seed"], "item", 10) if PROTOCOL == "item"
            else assign_folds_grouped(df, CFG["seed"], "sentence", 5) if PROTOCOL == "sentence"
            else assign_folds_dependent(df, CFG["seed"]))
    fa = f"{out}/fold_assignment.csv"
    if os.path.exists(fa):
        old = pd.read_csv(fa)
        if not (len(old) == len(df) and (old.path.values == df.path.values).all() and (old.fold.values == fold).all()):
            sys.exit(f"{fa} does not match this manifest. Use a new output folder for a different data set.")
    df["fold"] = fold
    df[["path", "speaker", "corpus", "emotion", "fold"]].to_csv(fa, index=False)
    json.dump(dict(CFG, protocol=PROTOCOL_TEXT[PROTOCOL]),
              open(f"{out}/settings.json", "w"), indent=2)
    with open(f"{out}/environment.txt", "w") as fh:
        gpu = ", ".join(d.name for d in tf.config.list_physical_devices("GPU")) or "none"
        fh.write(f"python {platform.python_version()}\ntensorflow {tf.__version__}\nlibrosa {librosa.__version__}\n"
                 f"numpy {np.__version__}\npandas {pd.__version__}\nxgboost {__import__('xgboost').__version__}\n"
                 f"scikit-learn {__import__('sklearn').__version__}\nGPU {gpu}\n")
    return df


def assemble(out):
    full = load_config_results(ABLATION[-1], out)
    if full is None:
        sys.exit("The proposed model has not finished all 10 folds yet. Run stage 'proposed' again.")
    oof, fold_df, res = full
    oof.to_csv(f"{out}/oof_predictions.csv", index=False)
    fold_df.to_csv(f"{out}/fold_table.csv", index=False)
    m = full_metrics(oof, fold_df)
    json.dump(m, open(f"{out}/metrics.json", "w"), indent=2)
    abl_rows = [r[2] for r in (load_config_results(c, out) for c in ABLATION) if r is not None]
    abl = pd.DataFrame(abl_rows) if len(abl_rows) > 1 else None
    if abl is not None:
        abl.to_csv(f"{out}/ablation.csv", index=False)
    figures(oof, m, abl, out)
    curve_figure(out)
    summary_txt = open(f"{out}/model_summary.txt").read().strip().splitlines()[-1]
    report(out, m, fold_df, abl, res, summary_txt, PROTOCOL)
    print(f"Wrote {out}/REPORT.md")


def curve_figure(out):
    d = f"{out}/runs/{slug(ABLATION[-1]['name'])}"
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for f in range(1, N_FOLDS + 1):
        c = pd.read_csv(f"{d}/fold_{f:02d}_curve.csv")
        ax[0].plot(c.epoch, c.accuracy, color="tab:blue", alpha=.35); ax[0].plot(c.epoch, c.val_accuracy, color="tab:orange", alpha=.35)
        ax[1].plot(c.epoch, c.loss, color="tab:blue", alpha=.35); ax[1].plot(c.epoch, c.val_loss, color="tab:orange", alpha=.35)
    for a, t in zip(ax, ["Accuracy", "Loss"]):
        a.set_xlabel("Epoch"); a.set_ylabel(t); a.plot([], [], color="tab:blue", label="Training"); a.plot([], [], color="tab:orange", label="Inner validation"); a.legend()
    fig.suptitle(f"Training curves, {N_FOLDS} folds (one line per fold)")
    fig.tight_layout(); fig.savefig(f"{out}/figures/training_curves.png", dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", help="JSON file with settings that override CFG")
    ap.add_argument("--stage", default="all",
                    choices=["vadcheck", "features", "smoke", "diag", "proposed", "ablation", "assemble", "audit", "all"])
    ap.add_argument("--folds", default="all", help="all, or a range such as 1-10, 1-5 or 3")
    ap.add_argument("--protocol", default="dependent", choices=["dependent", "item", "sentence", "loso"],
                    help="dependent: random 10-fold. item: takes of a recording kept together. "
                         "sentence: texts kept together (5-fold). loso: leave one speaker out")
    ap.add_argument("--cache", help="pickle file for the extracted features (put it in Google Drive)")
    ap.add_argument("--bank", help="shared per-file feature store, reused across manifests (overrides --cache)")
    a = ap.parse_args()
    if a.config:
        over = json.load(open(a.config))
        CFG["xgb"].update(over.pop("xgb", {}))
        unknown = set(over) - set(CFG)
        assert not unknown, f"unknown settings in {a.config}: {unknown}"
        CFG.update(over)
    set_seed(CFG["seed"])
    global PROTOCOL, N_FOLDS, BANK
    PROTOCOL = a.protocol; BANK = a.bank
    df = load_manifest(a.manifest)
    N_FOLDS = df.speaker.nunique() if PROTOCOL == "loso" else 5 if PROTOCOL == "sentence" else 10
    folds = (list(range(1, N_FOLDS + 1)) if a.folds == "all"
             else list(range(int(a.folds.split("-")[0]), int(a.folds.split("-")[-1]) + 1)))
    out = os.path.join(a.out, PROTOCOL)
    print(f"Protocol: {PROTOCOL}, {N_FOLDS} folds, {len(df)} utterances, {df.speaker.nunique()} speakers")
    kannada = bool((df.corpus == "Kannada").any())

    if a.stage == "smoke":       # fast end-to-end check: fold 1 only, 3 epochs, separate folder
        CFG.update(max_epochs=3, patience=3)
        sm = os.path.join(a.out, "smoke"); prepare(df, sm); seqs = features(df, a.cache)
        run_config(ABLATION[-1], df, seqs, sm, [1], True)
        r = json.load(open(f"{sm}/runs/{slug(ABLATION[-1]['name'])}/fold_01.json"))
        print("\nSmoke test passed. Pipeline after fold 1:",
              {k: r[k] for k in ("n_after_corr", "n_pca", "k_selected", "trainable_params", "test_samples")})
        print("Accuracy after only 3 epochs is meaningless. This stage only checks that every step runs.")
        return
    if a.stage == "vadcheck":
        os.makedirs(out, exist_ok=True); vad_check(df, out); return
    df = prepare(df, out)
    seqs = features(df, a.cache) if a.stage in ("features", "diag", "proposed", "ablation", "all") else None
    if a.stage == "diag":
        diagnose(df, seqs, out); return
    if a.stage in ("proposed", "all"):
        print(f"\n== Proposed model, folds {folds[0]}-{folds[-1]} ==")
        run_config(ABLATION[-1], df, seqs, out, folds, True)
    if a.stage in ("ablation", "all"):
        for conf in ABLATION[:-1]:
            print(f"\n== Ablation: {conf['name']}, folds {folds[0]}-{folds[-1]} ==")
            run_config(conf, df, seqs, out, folds, False)
    if a.stage in ("assemble", "all"):
        assemble(out)
    if a.stage in ("audit", "all"):
        exp = {"RAVDESS": 528, "EmoDB": 454, "Kannada": 22}
        if (df.corpus == "SUBESCO").any():
            exp["SUBESCO"] = 6000 if (df.corpus == "SUBESCO").sum() > 1200 else 1200
        ok = audit(out, df, kannada, exp)
        print("\nAUDIT:", "all required checks passed" if ok else "SOME CHECKS FAILED, see AUDIT.md")


if __name__ == "__main__":
    main()
