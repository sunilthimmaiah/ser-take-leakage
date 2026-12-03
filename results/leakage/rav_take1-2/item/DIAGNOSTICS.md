# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 10 folds as the item protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 51.64 | 57.09 |
| 2 | 55.84 | 64.23 |
| 3 | 52.19 | 62.04 |
| 4 | 57.41 | 67.04 |
| 5 | 58.05 | 61.05 |
| 6 | 59.34 | 67.4 |
| 7 | 55.02 | 66.54 |
| 8 | 54.28 | 57.99 |
| 9 | 52.42 | 63.2 |
| 10 | 50.74 | 58.89 |

Mean: logistic regression 54.69%, XGBoost 62.55%

Pooled (all utterances): logistic regression 54.69%, XGBoost 62.55%

Pooled XGBoost accuracy by corpus: EmoDB 75.8%, RAVDESS 61.6%, SUBESCO 58.3%

## 3. Sequence length (frames of 10 ms)
min 97, median 203, max 898
