# Experiment report

Run date: 2026-12-01 06:26. Protocol: leave-one-speaker-out, 54 folds, 2182 utterances, 54 speakers.

## Point 1 and 2: features and architecture
- Frame features before selection: 13 MFCC + 13 Delta-MFCC = 26
- Features after correlation filter: 26 (median over folds)
- PCA components: 23 (median), explained variance 0.956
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
| 1 | EMO_03 | 0 | 1 | 0 | 0 | 44 | 21 | 47.73 | 5 |
| 2 | EMO_08 | 0 | 1 | 0 | 0 | 48 | 29 | 60.42 | 6 |
| 3 | EMO_09 | 0 | 1 | 0 | 0 | 39 | 21 | 53.85 | 7 |
| 4 | EMO_10 | 0 | 1 | 0 | 0 | 30 | 19 | 63.33 | 7 |
| 5 | EMO_11 | 0 | 1 | 0 | 0 | 47 | 31 | 65.96 | 4 |
| 6 | EMO_12 | 0 | 1 | 0 | 0 | 30 | 15 | 50.0 | 7 |
| 7 | EMO_13 | 0 | 1 | 0 | 0 | 51 | 29 | 56.86 | 3 |
| 8 | EMO_14 | 0 | 1 | 0 | 0 | 61 | 32 | 52.46 | 6 |
| 9 | EMO_15 | 0 | 1 | 0 | 0 | 47 | 29 | 61.7 | 4 |
| 10 | EMO_16 | 0 | 1 | 0 | 0 | 57 | 26 | 45.61 | 5 |
| 11 | RAV_01 | 1 | 0 | 0 | 0 | 22 | 13 | 59.09 | 4 |
| 12 | RAV_02 | 1 | 0 | 0 | 0 | 22 | 13 | 59.09 | 3 |
| 13 | RAV_03 | 1 | 0 | 0 | 0 | 22 | 10 | 45.45 | 5 |
| 14 | RAV_04 | 1 | 0 | 0 | 0 | 22 | 9 | 40.91 | 7 |
| 15 | RAV_05 | 1 | 0 | 0 | 0 | 22 | 10 | 45.45 | 5 |
| 16 | RAV_06 | 1 | 0 | 0 | 0 | 22 | 10 | 45.45 | 3 |
| 17 | RAV_07 | 1 | 0 | 0 | 0 | 22 | 12 | 54.55 | 5 |
| 18 | RAV_08 | 1 | 0 | 0 | 0 | 22 | 13 | 59.09 | 5 |
| 19 | RAV_09 | 1 | 0 | 0 | 0 | 22 | 6 | 27.27 | 5 |
| 20 | RAV_10 | 1 | 0 | 0 | 0 | 22 | 12 | 54.55 | 3 |
| 21 | RAV_11 | 1 | 0 | 0 | 0 | 22 | 10 | 45.45 | 5 |
| 22 | RAV_12 | 1 | 0 | 0 | 0 | 22 | 14 | 63.64 | 5 |
| 23 | RAV_13 | 1 | 0 | 0 | 0 | 22 | 10 | 45.45 | 4 |
| 24 | RAV_14 | 1 | 0 | 0 | 0 | 22 | 8 | 36.36 | 4 |
| 25 | RAV_15 | 1 | 0 | 0 | 0 | 22 | 9 | 40.91 | 5 |
| 26 | RAV_16 | 1 | 0 | 0 | 0 | 22 | 12 | 54.55 | 4 |
| 27 | RAV_17 | 1 | 0 | 0 | 0 | 22 | 5 | 22.73 | 6 |
| 28 | RAV_18 | 1 | 0 | 0 | 0 | 22 | 11 | 50.0 | 6 |
| 29 | RAV_19 | 1 | 0 | 0 | 0 | 22 | 8 | 36.36 | 7 |
| 30 | RAV_20 | 1 | 0 | 0 | 0 | 22 | 7 | 31.82 | 6 |
| 31 | RAV_21 | 1 | 0 | 0 | 0 | 22 | 11 | 50.0 | 5 |
| 32 | RAV_22 | 1 | 0 | 0 | 0 | 22 | 7 | 31.82 | 3 |
| 33 | RAV_23 | 1 | 0 | 0 | 0 | 22 | 10 | 45.45 | 5 |
| 34 | RAV_24 | 1 | 0 | 0 | 0 | 22 | 12 | 54.55 | 5 |
| 35 | SUB_F01 | 0 | 0 | 1 | 0 | 60 | 16 | 26.67 | 3 |
| 36 | SUB_F02 | 0 | 0 | 1 | 0 | 60 | 36 | 60.0 | 6 |
| 37 | SUB_F03 | 0 | 0 | 1 | 0 | 60 | 23 | 38.33 | 3 |
| 38 | SUB_F04 | 0 | 0 | 1 | 0 | 60 | 21 | 35.0 | 5 |
| 39 | SUB_F05 | 0 | 0 | 1 | 0 | 60 | 32 | 53.33 | 8 |
| 40 | SUB_F06 | 0 | 0 | 1 | 0 | 60 | 26 | 43.33 | 2 |
| 41 | SUB_F07 | 0 | 0 | 1 | 0 | 60 | 36 | 60.0 | 5 |
| 42 | SUB_F08 | 0 | 0 | 1 | 0 | 60 | 27 | 45.0 | 7 |
| 43 | SUB_F09 | 0 | 0 | 1 | 0 | 60 | 15 | 25.0 | 9 |
| 44 | SUB_F10 | 0 | 0 | 1 | 0 | 60 | 30 | 50.0 | 6 |
| 45 | SUB_M01 | 0 | 0 | 1 | 0 | 60 | 19 | 31.67 | 9 |
| 46 | SUB_M02 | 0 | 0 | 1 | 0 | 60 | 27 | 45.0 | 4 |
| 47 | SUB_M03 | 0 | 0 | 1 | 0 | 60 | 32 | 53.33 | 10 |
| 48 | SUB_M04 | 0 | 0 | 1 | 0 | 60 | 30 | 50.0 | 5 |
| 49 | SUB_M05 | 0 | 0 | 1 | 0 | 60 | 26 | 43.33 | 5 |
| 50 | SUB_M06 | 0 | 0 | 1 | 0 | 60 | 31 | 51.67 | 4 |
| 51 | SUB_M07 | 0 | 0 | 1 | 0 | 60 | 29 | 48.33 | 4 |
| 52 | SUB_M08 | 0 | 0 | 1 | 0 | 60 | 24 | 40.0 | 4 |
| 53 | SUB_M09 | 0 | 0 | 1 | 0 | 60 | 19 | 31.67 | 5 |
| 54 | SUB_M10 | 0 | 0 | 1 | 0 | 60 | 29 | 48.33 | 7 |

Speaker overlap between training and test: none (checked by assertion in every fold).
The epoch is chosen by early stopping on an inner validation set drawn from the training part of each fold. The test fold is never used to choose the epoch or any setting.

## Point 8: results (Tables 5, 9, Figs. 13 to 17)
- Pooled out-of-fold accuracy: 1022/2182 = 46.84%
- Mean fold accuracy: 47.0% ± 10.69% (SD), 95% CI 44.08% to 49.92%
- Macro precision / recall / F1: 45.86 / 46.31 / 45.81%
- Cohen's kappa 0.36, MCC 0.361, out-of-fold log loss 1.4202

| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| EmoDB | 252/454 | 55.51 | 50.82 | 50.8 | 50.05 |
| RAVDESS | 242/528 | 45.83 | 43.91 | 43.75 | 43.58 |
| SUBESCO | 528/1200 | 44.0 | 42.54 | 44.0 | 42.49 |

| Class | Precision | Recall | F1 | AUC | n |
|---|---|---|---|---|---|
| Angry | 55.44 | 63.83 | 59.34 | 0.862 | 423 |
| Disgust | 36.43 | 27.49 | 31.33 | 0.71 | 342 |
| Fear | 51.65 | 51.51 | 51.58 | 0.797 | 365 |
| Happy | 39.41 | 43.6 | 41.4 | 0.748 | 367 |
| Neutral | 49.07 | 56.27 | 52.42 | 0.878 | 327 |
| Sad | 43.15 | 35.2 | 38.77 | 0.768 | 358 |

Largest confusions (Table 9):
- Disgust -> Angry: 83 samples, 24.27%
- Sad -> Neutral: 81 samples, 22.63%
- Neutral -> Sad: 65 samples, 19.88%
- Happy -> Angry: 67 samples, 18.26%
- Sad -> Happy: 64 samples, 17.88%
- Disgust -> Happy: 61 samples, 17.84%

## Table 6: training curve (mean over folds, at the chosen epoch)
- Training accuracy 59.97%, inner-validation accuracy 49.06%
- Training loss 1.0428, inner-validation loss 1.3232
- Best epoch: median 5, range 2 to 10

## Table 8: cost of the proposed model
- Total training time, 10 folds: 76.9 min. Inference: 16.61 ms per utterance
- Hardware: x86_64, Linux 6.6.159+, GPU: /physical_device:GPU:0
