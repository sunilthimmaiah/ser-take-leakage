# Take leakage in acted speech emotion recognition

Code, fold assignments and predictions for the paper:

> S. Thimmaiah, R. Jayaramu, Vinay N A, *Speech Emotion Recognition with XGBoost-Based Feature Selection and Bi-LSTM Learning: A Leakage-Controlled Evaluation in Three Languages*, submitted to Natural Language Processing Journal (Elsevier).

Acted SER corpora record the same speaker reading the same sentence several times. A random split puts near-identical takes in training and test. This repository measures how much that inflates accuracy, and for which models.

## What is here

| Folder | Contents |
|---|---|
| `src/` | All code. Feature extraction, the four models, the four split protocols, the audit and the figure scripts |
| `configs/settings.json` | The exact settings used for every run in the paper |
| `notebooks/run_colab.ipynb` | Runs every stage on a free Colab T4 GPU |
| `results/` | Manifests, fold assignments, per-utterance predictions, metrics, audit reports and the figures of the paper (`results/leakage/figures/`) |

## Data

The audio is not included. Download each corpus from its source and accept its licence.

| Corpus | Language | Source | Licence |
|---|---|---|---|
| RAVDESS (speech) | English | [Zenodo 1188976](https://zenodo.org/records/1188976) | CC BY-NC-SA 4.0 |
| EmoDB | German | [emodb.bilderbar.info](http://emodb.bilderbar.info) | Free for research |
| SUBESCO v1.1 | Bangla | [Zenodo 4526477](https://zenodo.org/records/4526477) | CC BY 4.0 |

The notebook downloads all three.

## Install

```
pip install -r requirements.txt
```

Python 3.10 or later. A GPU is needed only for the Bi-LSTM and XLS-R stages.

## Run

The simplest route is `notebooks/run_colab.ipynb`. Run the stages in order. Each stage prints DONE. Finished folds are skipped on a restart.

From the command line:

```
# 1. List of utterances. Main condition: RAVDESS 528 + EmoDB 454 + SUBESCO take 1 (1,200) = 2,182
python src/make_manifest.py --ravdess RAVDESS_DIR --emodb EMODB_WAV_DIR --subesco SUBESCO_DIR \
       --subesco-take 1 --out manifest.csv

# 2. Bi-LSTM (XGBoost-selected MFCC + delta features)
python src/rerun_ser.py --manifest manifest.csv --out out --config configs/settings.json \
       --cache feats.pkl --protocol loso --stage all

# 3. XGBoost and logistic regression on MFCC statistics
python src/rerun_ser.py --manifest manifest.csv --out out --config configs/settings.json \
       --cache feats.pkl --protocol loso --stage diag

# 4. Frozen XLS-R 300M (layer 12) + logistic regression
python src/ssl_eval.py --manifest manifest.csv --out out --protocol loso \
       --bank ssl_bank.pkl --settings configs/settings.json

# 5. Leakage table and figures
python src/leakage_summary.py --root LEAKAGE_DIR --out leakage_table.csv
python src/make_figures.py --root RUN_ROOT
```

## Split protocols

`--protocol` selects the split. The data and the models stay the same.

| Flag | Name in the paper | Folds | What is kept out of training |
|---|---|---|---|
| `dependent` | SD-random | 10 | Nothing. Files go to folds at random |
| `item` | SD-grouped | 10 | Every take of the test recording (speaker × sentence × emotion × intensity) |
| `sentence` | TI | 5 | Every file of the test sentence text |
| `loso` | SI-LOSO | 54 | Every file of the test speaker |

The gap between `dependent` and `item` on the same data is the take leakage.

## Take conditions

`make_manifest.py` builds five conditions. Only the number of near-duplicate takes changes.

| Condition | RAVDESS takes | SUBESCO takes | Utterances |
|---|---|---|---|
| `sub_take1` | 1 | 1 | 2,182 |
| `sub_take1-2` | 1 | 1–2 | 3,382 |
| `sub_take1-3` | 1 | 1–3 | 4,582 |
| `sub_take1-5` | 1 | 1–5 | 6,982 |
| `rav_take1-2` | 1–2 | 1 | 2,710 |

## No leakage inside the pipeline

- Standardisation, the correlation filter, PCA, the XGBoost ranking and RFE are fitted on the training part of each fold only.
- Early stopping uses an inner validation set drawn from the training part, with the same grouping as the outer split.
- The test fold is never used to choose an epoch or a setting.

## Audit

`rerun_ser.py --stage audit` re-derives every reported number from the saved predictions and writes `AUDIT.md`. `make_figures.py` checks the LOSO accuracies (Bi-LSTM 46.84%, XGBoost 55.41%, XLS-R 83.36%) before it draws anything.

## Results

`results/` holds, for every condition and protocol:

- `manifest.csv`: every utterance with its corpus, speaker, sentence, emotion and take
- `fold_assignment.csv`: the fold of every utterance
- `oof_predictions.csv` and `ssl_predictions.csv`: true and predicted class for every utterance
- `metrics.json`, `REPORT.md` and `AUDIT.md`

Use the fold files to compare a new model on exactly our splits.

## Citation

If you use this code or the fold files, please cite the paper. See `CITATION.cff`.

## Licence

Code: MIT licence (see `LICENSE`). The corpora keep their own licences.
