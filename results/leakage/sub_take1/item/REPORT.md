# Experiment report

Run date: 2026-12-01 16:11. Protocol: speaker-dependent, 10-fold, all takes of a recording item kept in one fold, 10 folds, 2182 utterances, 54 speakers.

## Point 1 and 2: features and architecture
- Frame features before selection: 13 MFCC + 13 Delta-MFCC = 26
- Features after correlation filter: 26 (median over folds)
- PCA components: 23 (median), explained variance 0.955
- Features selected by XGBoost-RFE (k): 12
- Sequence length T: up to 1000 frames (10 s), zero-padded and masked
- Bi-LSTM: 2 layers, 64 units per direction, layer 1 returns the full sequence, layer 2 returns its last hidden state, dropout 0.3, no dense or pooling layer before Softmax
- Trainable parameters: 139014

## Point 3: settings (Table 7b)
```
{
  "seed": 42,
  "sr": 16000,
  "n_mfcc": 13,
  "win_ms": 25,
  "hop_ms": 10,
  "preemph": 0.97,
  "max_frames": 1000,
  "vad": "teo",
  "teo_hi": 0.003,
  "teo_lo": 0.0003,
  "peak_norm": false,
  "corr_threshold": 0.9,
  "pca_variance": 0.95,
  "xgb": {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "importance_type": "gain"
  },
  "rfe_k": 12,
  "rfe_step": 1,
  "units": 64,
  "dropout": 0.3,
  "lr": 0.001,
  "batch": 32,
  "max_epochs": 100,
  "patience": 15,
  "inner_val_fraction": 0.15
}
```

## Point 6: folds (Table 5b)
| fold | test_speaker | ravdess_actors | emodb_speakers | subesco_speakers | kannada_speakers | test_samples | correct | fold_accuracy | best_epoch |
|---|---|---|---|---|---|---|---|---|---|
| 1 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 217 | 113 | 52.07 | 5 |
| 2 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 216 | 121 | 56.02 | 7 |
| 3 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 219 | 117 | 53.42 | 13 |
| 4 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 218 | 115 | 52.75 | 7 |
| 5 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 221 | 103 | 46.61 | 7 |
| 6 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 219 | 117 | 53.42 | 7 |
| 7 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 220 | 114 | 51.82 | 4 |
| 8 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 217 | 114 | 52.53 | 7 |
| 9 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 218 | 116 | 53.21 | 16 |
| 10 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 217 | 116 | 53.46 | 9 |

Speaker overlap between training and test: yes. On average 54.0 test-fold speakers also appear in training (speaker-dependent protocol).
The epoch is chosen by early stopping on an inner validation set drawn from the training part of each fold. The test fold is never used to choose the epoch or any setting.

## Point 8: results (Tables 5, 9, Figs. 13 to 17)
- Pooled out-of-fold accuracy: 1146/2182 = 52.52%
- Mean fold accuracy: 52.53% ± 2.38% (SD), 95% CI 50.83% to 54.23%
- Macro precision / recall / F1: 51.71 / 52.2 / 51.74%
- Cohen's kappa 0.429, MCC 0.43, out-of-fold log loss 1.2792

| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| EmoDB | 274/454 | 60.35 | 56.56 | 56.45 | 55.56 |
| RAVDESS | 253/528 | 47.92 | 47.25 | 47.57 | 47.31 |
| SUBESCO | 619/1200 | 51.58 | 50.49 | 51.58 | 50.6 |

| Class | Precision | Recall | F1 | AUC | n |
|---|---|---|---|---|---|
| Angry | 57.88 | 65.96 | 61.66 | 0.889 | 423 |
| Disgust | 40.99 | 33.92 | 37.12 | 0.734 | 342 |
| Fear | 56.58 | 58.9 | 57.72 | 0.857 | 365 |
| Happy | 44.88 | 44.14 | 44.51 | 0.798 | 367 |
| Neutral | 58.24 | 66.97 | 62.3 | 0.911 | 327 |
| Sad | 51.67 | 43.3 | 47.11 | 0.826 | 358 |

Largest confusions (Table 9):
- Disgust -> Angry: 89 samples, 26.02%
- Sad -> Neutral: 77 samples, 21.51%
- Happy -> Angry: 64 samples, 17.44%
- Disgust -> Happy: 52 samples, 15.2%
- Neutral -> Sad: 45 samples, 13.76%
- Angry -> Happy: 57 samples, 13.48%

## Table 6: training curve (mean over folds, at the chosen epoch)
- Training accuracy 67.24%, inner-validation accuracy 54.53%
- Training loss 0.8663, inner-validation loss 1.1906
- Best epoch: median 7, range 4 to 16

## Table 8: cost of the proposed model
- Total training time, 10 folds: 15.3 min. Inference: 2.88 ms per utterance
- Hardware: x86_64, Linux 6.6.159+, GPU: /physical_device:GPU:0
