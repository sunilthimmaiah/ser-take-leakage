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
| sentence: every sentence sits in exactly one fold | PASS | 22 groups |
| Proposed model: all 10 folds finished | PASS |  |
| Predictions cover every utterance once | PASS |  |
| Prediction fold = assigned fold | PASS |  |
| Prediction label = manifest label | PASS |  |
| Fold 1 accuracy = 73/163 | PASS | reported 44.79% |
| Fold 2 accuracy = 104/240 | PASS | reported 43.33% |
| Fold 3 accuracy = 246/721 | PASS | reported 34.12% |
| Fold 4 accuracy = 236/493 | PASS | reported 47.87% |
| Fold 5 accuracy = 253/565 | PASS | reported 44.78% |
| No test utterance used for training or epoch choice | PASS | asserted inside every fold |
| Same settings in every fold | PASS |  |
| RFE keeps fewer features than PCA gives | PASS | k = [12], PCA = [23] |
| Confusion-matrix rows = class sizes | PASS |  |
| Confusion-matrix diagonal = pooled correct | PASS |  |
| Per-corpus correct counts add up to pooled correct | PASS |  |
| Mean, SD and CI recomputed from fold accuracies | PASS | 42.98 ± 5.22, CI 36.49-49.46 |
| Ablation 'MFCC + RNN' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + PCA + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
