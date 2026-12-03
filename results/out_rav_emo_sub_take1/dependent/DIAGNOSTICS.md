# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 49.77 | 60.27 |
| 2 | 56.16 | 61.64 |
| 3 | 55.96 | 60.55 |
| 4 | 53.67 | 61.93 |
| 5 | 55.96 | 63.3 |
| 6 | 56.42 | 60.55 |
| 7 | 56.42 | 65.14 |
| 8 | 55.96 | 58.26 |
| 9 | 54.13 | 66.51 |
| 10 | 55.5 | 64.68 |

Mean: logistic regression 55.00%, XGBoost 62.28%

## 3. Sequence length (frames of 10 ms)
min 97, median 210, max 898
