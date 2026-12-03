# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the item protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 52.61 | 61.09 |
| 2 | 61.01 | 63.88 |
| 3 | 53.74 | 60.35 |
| 4 | 59.96 | 69.58 |
| 5 | 54.62 | 62.58 |
| 6 | 54.29 | 63.96 |
| 7 | 55.31 | 65.08 |
| 8 | 51.52 | 61.69 |
| 9 | 53.71 | 63.1 |
| 10 | 57.24 | 64.91 |

Mean: logistic regression 55.40%, XGBoost 63.62%

Pooled (all utterances): logistic regression 55.39%, XGBoost 63.62%

Pooled XGBoost accuracy by corpus: EmoDB 72.9%, RAVDESS 57.8%, SUBESCO 63.3%

## 3. Sequence length (frames of 10 ms)
min 97, median 218, max 898
