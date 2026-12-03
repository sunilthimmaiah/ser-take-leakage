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
| Fold sizes differ by at most 1 | PASS | [218, 219] |
| Proposed model: all 10 folds finished | PASS |  |
| Predictions cover every utterance once | PASS |  |
| Prediction fold = assigned fold | PASS |  |
| Prediction label = manifest label | PASS |  |
| Fold 1 accuracy = 100/219 | PASS | reported 45.66% |
| Fold 2 accuracy = 116/219 | PASS | reported 52.97% |
| Fold 3 accuracy = 108/218 | PASS | reported 49.54% |
| Fold 4 accuracy = 106/218 | PASS | reported 48.62% |
| Fold 5 accuracy = 115/218 | PASS | reported 52.75% |
| Fold 6 accuracy = 114/218 | PASS | reported 52.29% |
| Fold 7 accuracy = 117/218 | PASS | reported 53.67% |
| Fold 8 accuracy = 120/218 | PASS | reported 55.05% |
| Fold 9 accuracy = 116/218 | PASS | reported 53.21% |
| Fold 10 accuracy = 115/218 | PASS | reported 52.75% |
| No test utterance used for training or epoch choice | PASS | asserted inside every fold |
| Same settings in every fold | PASS |  |
| RFE keeps fewer features than PCA gives | PASS | k = [12], PCA = [23] |
| Confusion-matrix rows = class sizes | PASS |  |
| Confusion-matrix diagonal = pooled correct | PASS |  |
| Per-corpus correct counts add up to pooled correct | PASS |  |
| Mean, SD and CI recomputed from fold accuracies | PASS | 51.65 ± 2.83, CI 49.63-53.68 |
| Ablation 'MFCC + RNN' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + PCA + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
