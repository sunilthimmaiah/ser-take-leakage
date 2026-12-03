# Experiment report

Run date: 2026-12-01 15:54. Protocol: speaker-dependent, 10-fold, utterances split at random (stratified by emotion), 10 folds, 2182 utterances, 54 speakers.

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
| 1 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 219 | 100 | 45.66 | 7 |
| 2 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 21 | 10 | 20 | 0 | 219 | 116 | 52.97 | 9 |
| 3 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 218 | 108 | 49.54 | 10 |
| 4 | EMO_03,EMO_08,EMO_10,EMO_11,EMO_13,EMO_1 | 23 | 8 | 20 | 0 | 218 | 106 | 48.62 | 7 |
| 5 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 20 | 10 | 20 | 0 | 218 | 115 | 52.75 | 4 |
| 6 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 218 | 114 | 52.29 | 8 |
| 7 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 218 | 117 | 53.67 | 7 |
| 8 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 218 | 120 | 55.05 | 6 |
| 9 | EMO_03,EMO_08,EMO_09,EMO_11,EMO_12,EMO_1 | 21 | 9 | 20 | 0 | 218 | 116 | 53.21 | 8 |
| 10 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 218 | 115 | 52.75 | 5 |

Speaker overlap between training and test: yes. On average 51.7 test-fold speakers also appear in training (speaker-dependent protocol).
The epoch is chosen by early stopping on an inner validation set drawn from the training part of each fold. The test fold is never used to choose the epoch or any setting.

## Point 8: results (Tables 5, 9, Figs. 13 to 17)
- Pooled out-of-fold accuracy: 1127/2182 = 51.65%
- Mean fold accuracy: 51.65% ± 2.83% (SD), 95% CI 49.63% to 53.68%
- Macro precision / recall / F1: 50.8 / 51.32 / 50.81%
- Cohen's kappa 0.419, MCC 0.42, out-of-fold log loss 1.2496

| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| EmoDB | 282/454 | 62.11 | 56.59 | 57.13 | 56.61 |
| RAVDESS | 247/528 | 46.78 | 45.9 | 46.35 | 45.95 |
| SUBESCO | 598/1200 | 49.83 | 49.19 | 49.83 | 49.04 |

| Class | Precision | Recall | F1 | AUC | n |
|---|---|---|---|---|---|
| Angry | 58.64 | 67.38 | 62.71 | 0.893 | 423 |
| Disgust | 35.85 | 33.33 | 34.55 | 0.757 | 342 |
| Fear | 57.91 | 53.15 | 55.43 | 0.857 | 365 |
| Happy | 48.26 | 41.69 | 44.74 | 0.804 | 367 |
| Neutral | 55.56 | 68.81 | 61.48 | 0.917 | 327 |
| Sad | 48.6 | 43.58 | 45.95 | 0.81 | 358 |

Largest confusions (Table 9):
- Disgust -> Angry: 87 samples, 25.44%
- Sad -> Neutral: 91 samples, 25.42%
- Happy -> Angry: 67 samples, 18.26%
- Neutral -> Sad: 53 samples, 16.21%
- Angry -> Disgust: 67 samples, 15.84%
- Happy -> Disgust: 55 samples, 14.99%

## Table 6: training curve (mean over folds, at the chosen epoch)
- Training accuracy 65.45%, inner-validation accuracy 53.59%
- Training loss 0.9028, inner-validation loss 1.2172
- Best epoch: median 7, range 4 to 10

## Table 8: cost of the proposed model
- Total training time, 10 folds: 14.6 min. Inference: 2.84 ms per utterance
- Hardware: x86_64, Linux 6.6.159+, GPU: /physical_device:GPU:0
