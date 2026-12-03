# Experiment report

Run date: 2026-12-01 17:15. Protocol: speaker-dependent, 10-fold, utterances split at random (stratified by emotion), 10 folds, 6982 utterances, 54 speakers.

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
| 1 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 699 | 510 | 72.96 | 14 |
| 2 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 699 | 532 | 76.11 | 17 |
| 3 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 21 | 10 | 20 | 0 | 698 | 498 | 71.35 | 14 |
| 4 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 23 | 10 | 20 | 0 | 698 | 527 | 75.5 | 20 |
| 5 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 21 | 10 | 20 | 0 | 698 | 523 | 74.93 | 20 |
| 6 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 18 | 10 | 20 | 0 | 698 | 531 | 76.07 | 15 |
| 7 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 698 | 512 | 73.35 | 12 |
| 8 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 698 | 507 | 72.64 | 14 |
| 9 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 21 | 10 | 20 | 0 | 698 | 530 | 75.93 | 15 |
| 10 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 22 | 10 | 20 | 0 | 698 | 481 | 68.91 | 10 |

Speaker overlap between training and test: yes. On average 51.6 test-fold speakers also appear in training (speaker-dependent protocol).
The epoch is chosen by early stopping on an inner validation set drawn from the training part of each fold. The test fold is never used to choose the epoch or any setting.

## Point 8: results (Tables 5, 9, Figs. 13 to 17)
- Pooled out-of-fold accuracy: 5151/6982 = 73.78%
- Mean fold accuracy: 73.77% ± 2.39% (SD), 95% CI 72.07% to 75.48%
- Macro precision / recall / F1: 73.77 / 73.8 / 73.76%
- Cohen's kappa 0.685, MCC 0.685, out-of-fold log loss 0.7811

| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| EmoDB | 255/454 | 56.17 | 53.32 | 53.88 | 53.34 |
| RAVDESS | 234/528 | 44.32 | 44.62 | 43.92 | 44.13 |
| SUBESCO | 4662/6000 | 77.7 | 77.69 | 77.7 | 77.65 |

| Class | Precision | Recall | F1 | AUC | n |
|---|---|---|---|---|---|
| Angry | 77.56 | 73.75 | 75.61 | 0.958 | 1223 |
| Disgust | 62.84 | 63.84 | 63.34 | 0.911 | 1142 |
| Fear | 78.91 | 76.74 | 77.81 | 0.956 | 1165 |
| Happy | 70.3 | 71.81 | 71.05 | 0.94 | 1167 |
| Neutral | 79.6 | 85.18 | 82.3 | 0.975 | 1127 |
| Sad | 73.4 | 71.5 | 72.44 | 0.941 | 1158 |

Largest confusions (Table 9):
- Angry -> Disgust: 183 samples, 14.96%
- Disgust -> Angry: 169 samples, 14.8%
- Sad -> Neutral: 130 samples, 11.23%
- Disgust -> Happy: 118 samples, 10.33%
- Happy -> Disgust: 118 samples, 10.11%
- Sad -> Happy: 97 samples, 8.38%

## Table 6: training curve (mean over folds, at the chosen epoch)
- Training accuracy 89.04%, inner-validation accuracy 74.67%
- Training loss 0.3070, inner-validation loss 0.7543
- Best epoch: median 14, range 10 to 20

## Table 8: cost of the proposed model
- Total training time, 10 folds: 54.4 min. Inference: 1.46 ms per utterance
- Hardware: x86_64, Linux 6.6.159+, GPU: /physical_device:GPU:0
