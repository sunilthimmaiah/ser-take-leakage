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
| item: every item sits in exactly one fold | PASS | 2126 groups |
| Proposed model: all 10 folds finished | PASS |  |
| Predictions cover every utterance once | PASS |  |
| Prediction fold = assigned fold | PASS |  |
| Prediction label = manifest label | PASS |  |
| Fold 1 accuracy = 391/695 | PASS | reported 56.26% |
| Fold 2 accuracy = 397/688 | PASS | reported 57.7% |
| Fold 3 accuracy = 375/699 | PASS | reported 53.65% |
| Fold 4 accuracy = 377/705 | PASS | reported 53.48% |
| Fold 5 accuracy = 391/703 | PASS | reported 55.62% |
| Fold 6 accuracy = 332/696 | PASS | reported 47.7% |
| Fold 7 accuracy = 376/701 | PASS | reported 53.64% |
| Fold 8 accuracy = 353/697 | PASS | reported 50.65% |
| Fold 9 accuracy = 341/690 | PASS | reported 49.42% |
| Fold 10 accuracy = 407/708 | PASS | reported 57.49% |
| No test utterance used for training or epoch choice | PASS | asserted inside every fold |
| Same settings in every fold | PASS |  |
| RFE keeps fewer features than PCA gives | PASS | k = [12], PCA = [23] |
| Confusion-matrix rows = class sizes | PASS |  |
| Confusion-matrix diagonal = pooled correct | PASS |  |
| Per-corpus correct counts add up to pooled correct | PASS |  |
| Mean, SD and CI recomputed from fold accuracies | PASS | 53.56 ± 3.40, CI 51.13-55.99 |
| Ablation 'MFCC + RNN' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
| Ablation 'MFCC + Delta + PCA + Bi-LSTM' finished | NOT RUN YET | optional, needed only for Table 4 |
