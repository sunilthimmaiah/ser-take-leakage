# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the item protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 59.91 | 63.13 |
| 2 | 56.94 | 62.5 |
| 3 | 49.32 | 60.73 |
| 4 | 51.83 | 61.93 |
| 5 | 56.11 | 63.8 |
| 6 | 53.42 | 61.19 |
| 7 | 55.45 | 66.36 |
| 8 | 55.76 | 62.21 |
| 9 | 54.13 | 62.39 |
| 10 | 53.92 | 57.14 |

Mean: logistic regression 54.68%, XGBoost 62.14%

Pooled (all utterances): logistic regression 54.67%, XGBoost 62.14%

Pooled XGBoost accuracy by corpus: EmoDB 76.7%, RAVDESS 56.1%, SUBESCO 59.3%

## 3. Sequence length (frames of 10 ms)
min 97, median 210, max 898
