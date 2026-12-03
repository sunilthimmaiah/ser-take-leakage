# Experiment report

Run date: 2026-12-01 16:18. Protocol: sentence-independent, 5-fold, all utterances of a sentence kept in one fold (speakers overlap), 5 folds, 2182 utterances, 54 speakers.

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
| 1 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 0 | 10 | 20 | 0 | 163 | 73 | 44.79 | 4 |
| 2 | SUB_F01,SUB_F02,SUB_F03,SUB_F04,SUB_F05, | 0 | 0 | 20 | 0 | 240 | 104 | 43.33 | 5 |
| 3 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 721 | 246 | 34.12 | 1 |
| 4 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 0 | 10 | 20 | 0 | 493 | 236 | 47.87 | 6 |
| 5 | EMO_03,EMO_08,EMO_09,EMO_10,EMO_11,EMO_1 | 24 | 10 | 20 | 0 | 565 | 253 | 44.78 | 4 |

Speaker overlap between training and test: yes. On average 37.6 test-fold speakers also appear in training (speaker-dependent protocol).
The epoch is chosen by early stopping on an inner validation set drawn from the training part of each fold. The test fold is never used to choose the epoch or any setting.

## Point 8: results (Tables 5, 9, Figs. 13 to 17)
- Pooled out-of-fold accuracy: 912/2182 = 41.8%
- Mean fold accuracy: 42.98% ± 5.22% (SD), 95% CI 36.49% to 49.46%
- Macro precision / recall / F1: 40.98 / 41.26 / 39.84%
- Cohen's kappa 0.299, MCC 0.303, out-of-fold log loss 1.476

| Corpus | Correct / n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| EmoDB | 220/454 | 48.46 | 43.67 | 44.67 | 43.84 |
| RAVDESS | 166/528 | 31.44 | 35.96 | 35.59 | 30.61 |
| SUBESCO | 526/1200 | 43.83 | 43.02 | 43.83 | 41.48 |

| Class | Precision | Recall | F1 | AUC | n |
|---|---|---|---|---|---|
| Angry | 44.52 | 63.36 | 52.29 | 0.818 | 423 |
| Disgust | 29.59 | 16.96 | 21.56 | 0.671 | 342 |
| Fear | 52.68 | 43.01 | 47.36 | 0.769 | 365 |
| Happy | 37.25 | 36.24 | 36.74 | 0.724 | 367 |
| Neutral | 40.08 | 61.16 | 48.43 | 0.845 | 327 |
| Sad | 41.74 | 26.82 | 32.65 | 0.746 | 358 |

Largest confusions (Table 9):
- Disgust -> Angry: 120 samples, 35.09%
- Sad -> Neutral: 122 samples, 34.08%
- Happy -> Angry: 103 samples, 28.07%
- Angry -> Happy: 80 samples, 18.91%
- Disgust -> Neutral: 59 samples, 17.25%
- Fear -> Angry: 59 samples, 16.16%

## Table 6: training curve (mean over folds, at the chosen epoch)
- Training accuracy 51.90%, inner-validation accuracy 44.25%
- Training loss 1.2183, inner-validation loss 1.4095
- Best epoch: median 4, range 1 to 6

## Table 8: cost of the proposed model
- Total training time, 10 folds: 5.5 min. Inference: 2.23 ms per utterance
- Hardware: x86_64, Linux 6.6.159+, GPU: /physical_device:GPU:0
