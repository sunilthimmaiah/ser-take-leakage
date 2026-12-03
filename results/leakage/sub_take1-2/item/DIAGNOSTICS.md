# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the item protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 55.72 | 61.14 |
| 2 | 57.14 | 64.29 |
| 3 | 51.61 | 58.36 |
| 4 | 56.68 | 59.35 |
| 5 | 56.01 | 63.05 |
| 6 | 58.06 | 68.91 |
| 7 | 55.56 | 63.16 |
| 8 | 52.08 | 62.8 |
| 9 | 58.58 | 69.23 |
| 10 | 56.21 | 62.72 |

Mean: logistic regression 55.77%, XGBoost 63.30%

Pooled (all utterances): logistic regression 55.77%, XGBoost 63.31%

Pooled XGBoost accuracy by corpus: EmoDB 74.7%, RAVDESS 56.2%, SUBESCO 62.7%

## 3. Sequence length (frames of 10 ms)
min 97, median 216, max 898
