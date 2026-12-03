# Experiment report

Run date: 2026-12-01 17:52. Protocol: speaker-dependent, 10-fold, all takes of a recording item kept in one fold, 10 folds, 6982 utterances, 54 speakers.

## Point 1 and 2: features and architecture
- Frame features before selection: 13 MFCC + 13 Delta-MFCC = 26
- Features after correlation filter: 26 (median over folds)
- PCA components: 23 (median), explained variance 0.959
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
| 1 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 695 | 391 | 56.26 | 3 |
| 2 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 688 | 397 | 57.7 | 4 |
| 3 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 699 | 375 | 53.65 | 4 |
| 4 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 705 | 377 | 53.48 | 4 |
| 5 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 703 | 391 | 55.62 | 4 |
| 6 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 696 | 332 | 47.7 | 4 |
| 7 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 701 | 376 | 53.64 | 3 |
| 8 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 697 | 353 | 50.65 | 2 |
| 9 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 690 | 341 | 49.42 | 4 |
| 10 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 708 | 407 | 57.49 | 4 |

Speaker overlap between training and test: yes. On average 53.1 test-fold speakers also appear in training (speaker-dependent protocol).
The epoch is chosen by early stopping on an inner validation set drawn from the training part of each fold. The test fold is never used to choose the epoch or any setting.

## Point 8: results (Tables 5, 9, Figs. 13 to 17)
- Pooled out-of-fold accuracy: 3740/6982 = 53.57%
- Mean fold accuracy: 53.56% ± 3.4% (SD), 95% CI 51.13% to 55.99%
- Macro precision / recall / F1: 52.94 / 53.53 / 53.15%
- Cohen's kappa 0.443, MCC 0.443, out-of-fold log loss 1.2013

| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| EmoDB | 217/454 | 47.8 | 46.93 | 47.55 | 45.97 |
| RAVDESS | 220/528 | 41.67 | 41.22 | 40.1 | 40.39 |
| SUBESCO | 3303/6000 | 55.05 | 54.24 | 55.05 | 54.48 |

| Class | Precision | Recall | F1 | AUC | n |
|---|---|---|---|---|---|
| Angry | 58.45 | 59.36 | 58.9 | 0.896 | 1223 |
| Disgust | 37.54 | 32.84 | 35.03 | 0.774 | 1142 |
| Fear | 60.56 | 63.26 | 61.88 | 0.87 | 1165 |
| Happy | 51.7 | 48.16 | 49.87 | 0.827 | 1167 |
| Neutral | 60.47 | 68.68 | 64.31 | 0.921 | 1127 |
| Sad | 48.92 | 48.88 | 48.9 | 0.826 | 1158 |

Largest confusions (Table 9):
- Disgust -> Angry: 320 samples, 28.02%
- Angry -> Disgust: 288 samples, 23.55%
- Sad -> Neutral: 248 samples, 21.42%
- Neutral -> Sad: 196 samples, 17.39%
- Happy -> Sad: 178 samples, 15.25%
- Disgust -> Happy: 162 samples, 14.19%

## Table 6: training curve (mean over folds, at the chosen epoch)
- Training accuracy 65.18%, inner-validation accuracy 54.36%
- Training loss 0.8970, inner-validation loss 1.1647
- Best epoch: median 4, range 2 to 4

## Table 8: cost of the proposed model
- Total training time, 10 folds: 34.3 min. Inference: 1.48 ms per utterance
- Hardware: x86_64, Linux 6.6.159+, GPU: /physical_device:GPU:0
