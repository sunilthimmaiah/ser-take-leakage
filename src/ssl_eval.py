"""
Frozen self-supervised speech model (XLS-R 300M) + logistic regression, on the same manifests, folds and protocols
as rerun_ser.py. Settings fixed before any test result was seen:

  model      facebook/wav2vec2-xls-r-300m (multilingual, 128 languages, Apache 2.0), frozen, no fine-tuning
  input      16 kHz mono, same TEO endpoint detection as the MFCC pipeline, cut at 10 s
  embedding  hidden states of transformer layer 12 (of 24), mean over time -> 1,024 values per utterance
  classifier standardisation + multinomial logistic regression
  C          chosen from {0.01, 0.1, 1} by 3-fold inner cross-validation on the training part only,
             grouped the same way as the outer split (speaker, item, sentence, or random)

Folds are read from <out>/<protocol>/fold_assignment.csv written by rerun_ser.py, so every model sees identical splits.

Usage:
  python ssl_eval.py --manifest M --out OUT --protocol loso --bank ssl_bank.pkl --settings my_settings.json
"""
import argparse, hashlib, json, os, pickle, time
import numpy as np, pandas as pd, librosa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
GROUP_COL = {"item": "item", "sentence": "sentence", "loso": "speaker"}
SR, WIN, HOP, MAX_S = 16000, 400, 160, 10.0


def teo_endpoints(y, hi, lo):
    """Same endpoint detection as rerun_ser.py (TEO, 3-frame smoothing, min-max scaling, double threshold)."""
    psi = np.abs(y[1:-1] ** 2 - y[:-2] * y[2:])
    if len(psi) < WIN:
        return 0, len(y)
    fr = librosa.util.frame(psi, frame_length=WIN, hop_length=HOP).mean(0)
    fr = np.convolve(fr, np.ones(3) / 3, mode="same")
    fr = (fr - fr.min()) / (fr.max() - fr.min() + 1e-12)
    above = np.where(fr > hi)[0]
    if len(above) == 0:
        return 0, len(y)
    a, b = above[0], above[-1]
    while a > 0 and fr[a - 1] > lo:
        a -= 1
    while b < len(fr) - 1 and fr[b + 1] > lo:
        b += 1
    return a * HOP, min(len(y), b * HOP + WIN)


class Embedder:
    def __init__(self, model_name, layer):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.fe = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.dev).eval()
        if self.dev == "cuda":
            self.model = self.model.half()
        self.layer = layer

    def __call__(self, y):
        x = self.fe(y, sampling_rate=SR, return_tensors="pt").input_values.to(self.dev)
        if self.dev == "cuda":
            x = x.half()
        with self.torch.no_grad():
            h = self.model(x, output_hidden_states=True).hidden_states[self.layer]   # (1, T, 1024)
        return h[0].float().mean(0).cpu().numpy().astype(np.float32)


def embeddings(df, bank, model_name, layer, vad):
    key = hashlib.md5(json.dumps([model_name, layer, vad]).encode()).hexdigest()[:10]
    store = {}
    if os.path.exists(bank):
        d = pickle.load(open(bank, "rb"))
        store = d["emb"] if d.get("key") == key else {}
    missing = [p for p in df.path if p not in store]
    print(f"Embedding bank: {len(df) - len(missing)} of {len(df)} ready, {len(missing)} to extract")
    if missing:
        emb = Embedder(model_name, layer)
        t0 = time.time()
        for i, p in enumerate(missing):
            y, _ = librosa.load(p, sr=SR, mono=True)
            if vad["vad"] == "teo":
                a, b = teo_endpoints(y, vad["teo_hi"], vad["teo_lo"]); y = y[a:b]
            store[p] = emb(y[: int(MAX_S * SR)])
            if (i + 1) % 200 == 0 or i + 1 == len(missing):
                print(f"  {i+1}/{len(missing)}  ({(time.time()-t0)/(i+1):.2f} s per file)")
                pickle.dump(dict(key=key, emb=store), open(bank + ".tmp", "wb")); os.replace(bank + ".tmp", bank)
    return np.stack([store[p] for p in df.path])


def inner_splits(y, groups, protocol, seed):
    if protocol in GROUP_COL and len(np.unique(groups)) >= 3:
        return list(GroupKFold(n_splits=3).split(np.zeros(len(y)), y, groups))
    return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def fit_predict(Xtr, ytr, gtr, Xte, protocol, seed):
    best_c, best = None, -1
    for c in (0.01, 0.1, 1.0):
        accs = []
        for a, b in inner_splits(ytr, gtr, protocol, seed):
            sc = StandardScaler().fit(Xtr[a])
            m = LogisticRegression(C=c, max_iter=2000).fit(sc.transform(Xtr[a]), ytr[a])
            accs.append(accuracy_score(ytr[b], m.predict(sc.transform(Xtr[b]))))
        if np.mean(accs) > best:
            best, best_c = np.mean(accs), c
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=best_c, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte)), best_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", required=True, choices=["dependent", "item", "sentence", "loso"])
    ap.add_argument("--bank", required=True); ap.add_argument("--settings", required=True)
    ap.add_argument("--model", default="facebook/wav2vec2-xls-r-300m"); ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    s = json.load(open(a.settings))
    vad = dict(vad=s.get("vad", "none"), teo_hi=s.get("teo_hi", 0.003), teo_lo=s.get("teo_lo", 0.0003))
    df = pd.read_csv(a.manifest)
    for c in ("item", "sentence"):
        if c not in df:
            df[c] = df.path
    df["y"] = df.emotion.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    pdir = os.path.join(a.out, a.protocol)
    fa = pd.read_csv(f"{pdir}/fold_assignment.csv")
    assert len(fa) == len(df) and (fa.path.values == df.path.values).all(), \
        "fold_assignment.csv does not match the manifest. Run rerun_ser.py --stage diag for this protocol first."
    df["fold"] = fa.fold.values
    X = embeddings(df, a.bank, a.model, a.layer, vad)
    gcol = GROUP_COL.get(a.protocol)
    rows, preds = [], []
    for f in sorted(df.fold.unique()):
        tr = np.where(df.fold != f)[0]; te = np.where(df.fold == f)[0]
        if gcol:
            assert not set(df[gcol].values[tr]) & set(df[gcol].values[te]), f"{gcol} leaked into training in fold {f}"
        P, c = fit_predict(X[tr], df.y.values[tr], df[gcol].values[tr] if gcol else None, X[te], a.protocol, a.seed + int(f))
        yp = P.argmax(1); ok = yp == df.y.values[te]
        rows.append(dict(fold=int(f), n=len(te), correct=int(ok.sum()), accuracy=round(100 * ok.mean(), 2), C=c))
        preds.append(pd.DataFrame(dict(path=df.path.values[te], corpus=df.corpus.values[te], speaker=df.speaker.values[te],
                                       fold=int(f), y_true=df.y.values[te], y_pred=yp)))
        if len(rows) % 10 == 0:
            print(f"  fold {f}: {rows[-1]['accuracy']}%")
    fd = pd.DataFrame(rows); pr = pd.concat(preds, ignore_index=True)
    fd.to_csv(f"{pdir}/ssl_folds.csv", index=False); pr.to_csv(f"{pdir}/ssl_predictions.csv", index=False)
    assert len(pr) == len(df) and pr.path.nunique() == len(df), "predictions do not cover every utterance once"
    yt, yp = pr.y_true.values, pr.y_pred.values
    summ = dict(model=a.model, layer=a.layer, protocol=a.protocol, n=len(df), folds=len(fd),
                pooled_accuracy=round(100 * accuracy_score(yt, yp), 2), mean_fold_accuracy=round(fd.accuracy.mean(), 2),
                sd_fold=round(fd.accuracy.std(ddof=1), 2), macro_f1=round(100 * f1_score(yt, yp, average="macro"), 2),
                kappa=round(cohen_kappa_score(yt, yp), 3),
                by_corpus={c: round(100 * accuracy_score(g.y_true, g.y_pred), 2) for c, g in pr.groupby("corpus")},
                C_chosen={str(k): int(v) for k, v in fd.C.value_counts().items()})
    json.dump(summ, open(f"{pdir}/ssl_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
