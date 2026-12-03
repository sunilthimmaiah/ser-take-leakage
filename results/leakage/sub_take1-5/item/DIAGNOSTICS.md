# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the item protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 54.53 | 63.02 |
| 2 | 58.14 | 64.68 |
| 3 | 56.94 | 64.66 |
| 4 | 53.33 | 59.86 |
| 5 | 54.34 | 63.58 |
| 6 | 56.32 | 61.06 |
| 7 | 56.78 | 67.48 |
| 8 | 54.81 | 67.43 |
| 9 | 58.41 | 58.12 |
| 10 | 61.72 | 66.38 |

Mean: logistic regression 56.53%, XGBoost 63.63%

Pooled (all utterances): logistic regression 56.53%, XGBoost 63.64%

Pooled XGBoost accuracy by corpus: EmoDB 72.2%, RAVDESS 52.3%, SUBESCO 64.0%

## 3. Sequence length (frames of 10 ms)
min 97, median 220, max 898
