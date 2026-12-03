# Audit of the re-run

| Check | Result | Detail |
|---|---|---|
| RAVDESS: 528 utterances | PASS | found 528 |
| EmoDB: 454 utterances | PASS | found 454 |
| No Kannada clips in this run | PASS |  |
| SUBESCO: 1200 utterances | PASS | found 1200 |
| RAVDESS: 24 actors | PASS |  |
| EmoDB: 10 speakers | PASS |  |
| SUBESCO: 20 speakers | PASS |  |
| Every utterance is in exactly one test fold | PASS |  |
| LOSO: each test fold holds exactly one speaker | PASS |  |
| LOSO: each speaker is tested in exactly one fold | PASS | 54 folds |
| Proposed model: all 10 folds finished | PASS |  |
| Predictions cover every utterance once | PASS |  |
| Prediction fold = assigned fold | PASS |  |
| Prediction label = manifest label | PASS |  |
| Fold 1 accuracy = 21/44 | PASS | reported 47.73% |
| Fold 2 accuracy = 29/48 | PASS | reported 60.42% |
| Fold 3 accuracy = 21/39 | PASS | reported 53.85% |
| Fold 4 accuracy = 19/30 | PASS | reported 63.33% |
| Fold 5 accuracy = 31/47 | PASS | reported 65.96% |
| Fold 6 accuracy = 15/30 | PASS | reported 50.0% |
| Fold 7 accuracy = 29/51 | PASS | reported 56.86% |
| Fold 8 accuracy = 32/61 | PASS | reported 52.46% |
| Fold 9 accuracy = 29/47 | PASS | reported 61.7% |
| Fold 10 accuracy = 26/57 | PASS | reported 45.61% |
| Fold 11 accuracy = 13/22 | PASS | reported 59.09% |
| Fold 12 accuracy = 13/22 | PASS | reported 59.09% |
| Fold 13 accuracy = 10/22 | PASS | reported 45.45% |
| Fold 14 accuracy = 9/22 | PASS | reported 40.91% |
| Fold 15 accuracy = 10/22 | PASS | reported 45.45% |
| Fold 16 accuracy = 10/22 | PASS | reported 45.45% |
| Fold 17 accuracy = 12/22 | PASS | reported 54.55% |
| Fold 18 accuracy = 13/22 | PASS | reported 59.09% |
| Fold 19 accuracy = 6/22 | PASS | reported 27.27% |
| Fold 20 accuracy = 12/22 | PASS | reported 54.55% |
| Fold 21 accuracy = 10/22 | PASS | reported 45.45% |
| Fold 22 accuracy = 14/22 | PASS | reported 63.64% |
| Fold 23 accuracy = 10/22 | PASS | reported 45.45% |
| Fold 24 accuracy = 8/22 | PASS | reported 36.36% |
| Fold 25 accuracy = 9/22 | PASS | reported 40.91% |
| Fold 26 accuracy = 12/22 | PASS | reported 54.55% |
| Fold 27 accuracy = 5/22 | PASS | reported 22.73% |
| Fold 28 accuracy = 11/22 | PASS | reported 50.0% |
| Fold 29 accuracy = 8/22 | PASS | reported 36.36% |
| Fold 30 accuracy = 7/22 | PASS | reported 31.82% |
| Fold 31 accuracy = 11/22 | PASS | reported 50.0% |
| Fold 32 accuracy = 7/22 | PASS | reported 31.82% |
| Fold 33 accuracy = 10/22 | PASS | reported 45.45% |
| Fold 34 accuracy = 12/22 | PASS | reported 54.55% |
| Fold 35 accuracy = 16/60 | PASS | reported 26.67% |
| Fold 36 accuracy = 36/60 | PASS | reported 60.0% |
| Fold 37 accuracy = 23/60 | PASS | reported 38.33% |
| Fold 38 accuracy = 21/60 | PASS | reported 35.0% |
| Fold 39 accuracy = 32/60 | PASS | reported 53.33% |
| Fold 40 accuracy = 26/60 | PASS | reported 43.33% |
| Fold 41 accuracy = 36/60 | PASS | reported 60.0% |
| Fold 42 accuracy = 27/60 | PASS | reported 45.0% |
| Fold 43 accuracy = 15/60 | PASS | reported 25.0% |
| Fold 44 accuracy = 30/60 | PASS | reported 50.0% |
| Fold 45 accuracy = 19/60 | PASS | reported 31.67% |
| Fold 46 accuracy = 27/60 | PASS | reported 45.0% |
| Fold 47 accuracy = 32/60 | PASS | reported 53.33% |
| Fold 48 accuracy = 30/60 | PASS | reported 50.0% |
| Fold 49 accuracy = 26/60 | PASS | reported 43.33% |
| Fold 50 accuracy = 31/60 | PASS | reported 51.67% |
| Fold 51 accuracy = 29/60 | PASS | reported 48.33% |
| Fold 52 accuracy = 24/60 | PASS | reported 40.0% |
| Fold 53 accuracy = 19/60 | PASS | reported 31.67% |
| Fold 54 accuracy = 29/60 | PASS | reported 48.33% |
| No test utterance used for training or epoch choice | PASS | asserted inside every fold |
| Same settings in every fold | PASS |  |
| RFE keeps fewer features than PCA gives | PASS | k = [12], PCA = [23] |
| Confusion-matrix rows = class sizes | PASS |  |
| Confusion-matrix diagonal = pooled correct | PASS |  |
| Per-corpus correct counts add up to pooled correct | PASS |  |
| Mean, SD and CI recomputed from fold accuracies | PASS | 47.00 ± 10.69, CI 44.08-49.92 |
| Ablation 'MFCC + RNN' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + PCA + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
