# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the dependent protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 57.73 | 74.51 |
| 2 | 57.52 | 76.03 |
| 3 | 55.9 | 76.86 |
| 4 | 59.61 | 75.33 |
| 5 | 58.52 | 74.24 |
| 6 | 63.32 | 79.69 |
| 7 | 58.73 | 79.26 |
| 8 | 56.11 | 74.89 |
| 9 | 58.52 | 73.14 |
| 10 | 56.99 | 72.05 |

Mean: logistic regression 58.30%, XGBoost 75.60%

Pooled (all utterances): logistic regression 58.29%, XGBoost 75.60%

Pooled XGBoost accuracy by corpus: EmoDB 76.7%, RAVDESS 52.8%, SUBESCO 78.8%

## 3. Sequence length (frames of 10 ms)
min 97, median 218, max 898
