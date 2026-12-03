# Diagnostics

## 1. Utterance-level baselines (mean and SD of the 26 frame features, same 5 folds as the sentence protocol)
These are not the proposed model. They show how much emotion information the features hold.

| fold | logreg | xgboost |
|---|---|---|
| 1 | 52.76 | 67.48 |
| 2 | 50.0 | 60.0 |
| 3 | 51.04 | 59.36 |
| 4 | 50.71 | 64.3 |
| 5 | 51.68 | 63.89 |

Mean: logistic regression 51.24%, XGBoost 63.01%

Pooled (all utterances): logistic regression 51.15%, XGBoost 62.33%

Pooled XGBoost accuracy by corpus: EmoDB 75.3%, RAVDESS 55.5%, SUBESCO 60.4%

## 3. Sequence length (frames of 10 ms)
min 97, median 210, max 898
