# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the dependent protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 58.41 | 69.62 |
| 2 | 51.33 | 71.09 |
| 3 | 55.92 | 71.89 |
| 4 | 54.14 | 66.27 |
| 5 | 56.21 | 70.71 |
| 6 | 58.88 | 71.3 |
| 7 | 58.28 | 71.89 |
| 8 | 60.06 | 74.26 |
| 9 | 56.21 | 69.82 |
| 10 | 61.24 | 73.67 |

Mean: logistic regression 57.07%, XGBoost 71.05%

Pooled (all utterances): logistic regression 57.07%, XGBoost 71.05%

Pooled XGBoost accuracy by corpus: EmoDB 78.0%, RAVDESS 56.2%, SUBESCO 73.0%

## 3. Sequence length (frames of 10 ms)
min 97, median 216, max 898
