# Experiment report

Run date: 2026-12-01 03:50. Protocol: speaker-dependent, 10-fold, utterances split at random (stratified by emotion), 10 folds, 2182 utterances, 54 speakers.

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
| 1 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 19 | 10 | 20 | 0 | 219 | 108 | 49.32 | 7 |
| 2 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 219 | 126 | 57.53 | 13 |
| 3 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 21 | 10 | 20 | 0 | 218 | 113 | 51.83 | 11 |
| 4 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 218 | 109 | 50.0 | 8 |
| 5 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 19 | 10 | 20 | 0 | 218 | 120 | 55.05 | 7 |
| 6 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 218 | 115 | 52.75 | 5 |
| 7 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 20 | 10 | 19 | 0 | 218 | 112 | 51.38 | 7 |
| 8 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 21 | 9 | 20 | 0 | 218 | 118 | 54.13 | 7 |
| 9 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 20 | 10 | 20 | 0 | 218 | 103 | 47.25 | 4 |
| 10 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 218 | 119 | 54.59 | 13 |

Speaker overlap between training and test: yes. On average 50.8 test-fold speakers also appear in training (speaker-dependent protocol).
The epoch is chosen by early stopping on an inner validation set drawn from the training part of each fold. The test fold is never used to choose the epoch or any setting.

## Point 8: results (Tables 5, 9, Figs. 13 to 17)
- Pooled out-of-fold accuracy: 1143/2182 = 52.38%
- Mean fold accuracy: 52.38% ± 3.06% (SD), 95% CI 50.19% to 54.57%
- Macro precision / recall / F1: 51.99 / 52.01 / 51.87%
- Cohen's kappa 0.427, MCC 0.428, out-of-fold log loss 1.2476

| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| EmoDB | 276/454 | 60.79 | 57.41 | 57.73 | 56.83 |
| RAVDESS | 257/528 | 48.67 | 48.21 | 48.26 | 47.99 |
| SUBESCO | 610/1200 | 50.83 | 50.65 | 50.83 | 50.46 |

| Class | Precision | Recall | F1 | AUC | n |
|---|---|---|---|---|---|
| Angry | 59.74 | 65.25 | 62.37 | 0.894 | 423 |
| Disgust | 44.01 | 36.55 | 39.94 | 0.766 | 342 |
| Fear | 57.23 | 50.96 | 53.91 | 0.859 | 365 |
| Happy | 47.85 | 48.5 | 48.17 | 0.817 | 367 |
| Neutral | 57.39 | 60.55 | 58.93 | 0.913 | 327 |
| Sad | 45.69 | 50.28 | 47.87 | 0.826 | 358 |

Largest confusions (Table 9):
- Neutral -> Sad: 77 samples, 23.55%
- Disgust -> Angry: 74 samples, 21.64%
- Sad -> Neutral: 63 samples, 17.6%
- Fear -> Sad: 59 samples, 16.16%
- Happy -> Angry: 58 samples, 15.8%
- Disgust -> Happy: 48 samples, 14.04%

## Table 6: training curve (mean over folds, at the chosen epoch)
- Training accuracy 69.37%, inner-validation accuracy 54.14%
- Training loss 0.8234, inner-validation loss 1.2388
- Best epoch: median 7, range 4 to 13

## Table 8: cost of the proposed model
- Total training time, 10 folds: 11.5 min. Inference: 2.48 ms per utterance
- Hardware: x86_64, Linux 6.6.159+, GPU: /physical_device:GPU:0
