# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the dependent protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 58.08 | 79.4 |
| 2 | 60.23 | 79.83 |
| 3 | 61.75 | 79.8 |
| 4 | 63.47 | 81.52 |
| 5 | 57.74 | 79.94 |
| 6 | 63.18 | 83.67 |
| 7 | 60.32 | 79.94 |
| 8 | 58.74 | 82.09 |
| 9 | 62.32 | 80.37 |
| 10 | 57.74 | 79.94 |

Mean: logistic regression 60.36%, XGBoost 80.65%

Pooled (all utterances): logistic regression 60.36%, XGBoost 80.65%

Pooled XGBoost accuracy by corpus: EmoDB 72.7%, RAVDESS 53.6%, SUBESCO 83.6%

## 3. Sequence length (frames of 10 ms)
min 97, median 220, max 898
