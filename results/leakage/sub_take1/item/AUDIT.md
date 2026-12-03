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
| item: every item sits in exactly one fold | PASS | 2126 groups |
| Proposed model: all 10 folds finished | PASS |  |
| Predictions cover every utterance once | PASS |  |
| Prediction fold = assigned fold | PASS |  |
| Prediction label = manifest label | PASS |  |
| Fold 1 accuracy = 113/217 | PASS | reported 52.07% |
| Fold 2 accuracy = 121/216 | PASS | reported 56.02% |
| Fold 3 accuracy = 117/219 | PASS | reported 53.42% |
| Fold 4 accuracy = 115/218 | PASS | reported 52.75% |
| Fold 5 accuracy = 103/221 | PASS | reported 46.61% |
| Fold 6 accuracy = 117/219 | PASS | reported 53.42% |
| Fold 7 accuracy = 114/220 | PASS | reported 51.82% |
| Fold 8 accuracy = 114/217 | PASS | reported 52.53% |
| Fold 9 accuracy = 116/218 | PASS | reported 53.21% |
| Fold 10 accuracy = 116/217 | PASS | reported 53.46% |
| No test utterance used for training or epoch choice | PASS | asserted inside every fold |
| Same settings in every fold | PASS |  |
| RFE keeps fewer features than PCA gives | PASS | k = [12], PCA = [23] |
| Confusion-matrix rows = class sizes | PASS |  |
| Confusion-matrix diagonal = pooled correct | PASS |  |
| Per-corpus correct counts add up to pooled correct | PASS |  |
| Mean, SD and CI recomputed from fold accuracies | PASS | 52.53 ± 2.38, CI 50.83-54.23 |
| Ablation 'MFCC + RNN' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + PCA + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
