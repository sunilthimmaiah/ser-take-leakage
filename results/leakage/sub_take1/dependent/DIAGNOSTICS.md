# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the dependent protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 51.6 | 58.9 |
| 2 | 52.97 | 68.04 |
| 3 | 54.13 | 64.68 |
| 4 | 56.88 | 62.39 |
| 5 | 50.92 | 66.06 |
| 6 | 54.59 | 64.68 |
| 7 | 59.17 | 62.39 |
| 8 | 60.09 | 65.14 |
| 9 | 60.55 | 67.43 |
| 10 | 53.67 | 62.84 |

Mean: logistic regression 55.46%, XGBoost 64.26%

Pooled (all utterances): logistic regression 55.45%, XGBoost 64.25%

Pooled XGBoost accuracy by corpus: EmoDB 78.2%, RAVDESS 58.7%, SUBESCO 61.4%

## 3. Sequence length (frames of 10 ms)
min 97, median 210, max 898
