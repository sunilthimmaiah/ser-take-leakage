# Audit of the re-run

| Check | Result | Detail |
|---|---|---|
| RAVDESS: 528 utterances | PASS | found 528 |
| EmoDB: 454 utterances | PASS | found 454 |
| No Kannada clips in this run | PASS |  |
| SUBESCO: 6000 utterances | PASS | found 6000 |
| RAVDESS: 24 actors | PASS |  |
| EmoDB: 10 speakers | PASS |  |
| SUBESCO: 20 speakers | PASS |  |
| Every utterance is in exactly one test fold | PASS |  |
| Fold sizes differ by at most 1 | PASS | [698, 699] |
| Proposed model: all 10 folds finished | PASS |  |
| Predictions cover every utterance once | PASS |  |
| Prediction fold = assigned fold | PASS |  |
| Prediction label = manifest label | PASS |  |
| Fold 1 accuracy = 510/699 | PASS | reported 72.96% |
| Fold 2 accuracy = 532/699 | PASS | reported 76.11% |
| Fold 3 accuracy = 498/698 | PASS | reported 71.35% |
| Fold 4 accuracy = 527/698 | PASS | reported 75.5% |
| Fold 5 accuracy = 523/698 | PASS | reported 74.93% |
| Fold 6 accuracy = 531/698 | PASS | reported 76.07% |
| Fold 7 accuracy = 512/698 | PASS | reported 73.35% |
| Fold 8 accuracy = 507/698 | PASS | reported 72.64% |
| Fold 9 accuracy = 530/698 | PASS | reported 75.93% |
| Fold 10 accuracy = 481/698 | PASS | reported 68.91% |
| No test utterance used for training or epoch choice | PASS | asserted inside every fold |
| Same settings in every fold | PASS |  |
| RFE keeps fewer features than PCA gives | PASS | k = [12], PCA = [23] |
| Confusion-matrix rows = class sizes | PASS |  |
| Confusion-matrix diagonal = pooled correct | PASS |  |
| Per-corpus correct counts add up to pooled correct | PASS |  |
| Mean, SD and CI recomputed from fold accuracies | PASS | 73.77 ± 2.39, CI 72.07-75.48 |
| Ablation 'MFCC + RNN' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + PCA + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
