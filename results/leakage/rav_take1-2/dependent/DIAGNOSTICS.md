# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the dependent protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 54.24 | 65.68 |
| 2 | 52.4 | 66.05 |
| 3 | 54.61 | 69.0 |
| 4 | 55.35 | 65.31 |
| 5 | 53.14 | 60.89 |
| 6 | 60.52 | 67.16 |
| 7 | 56.83 | 65.68 |
| 8 | 56.09 | 67.16 |
| 9 | 55.72 | 66.79 |
| 10 | 61.25 | 67.53 |

Mean: logistic regression 56.02%, XGBoost 66.12%

Pooled (all utterances): logistic regression 56.01%, XGBoost 66.13%

Pooled XGBoost accuracy by corpus: EmoDB 74.9%, RAVDESS 70.2%, SUBESCO 59.2%

## 3. Sequence length (frames of 10 ms)
min 97, median 203, max 898
