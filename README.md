# NHANES Metabolic Syndrome Predictor

A conformal inference model for predicting metabolic syndrome risk, trained on the [NHANES](https://www.cdc.gov/nchs/nhanes/) dataset and deployed as an interactive Streamlit web application.

## Overview

The model combines two neural networks:

- **Classifier (CE):** predicts P(metabolic syndrome | features) using a binary cross-entropy loss.
- **Quantile regressor (RR):** estimates conformity scores used to build prediction sets.

At inference time, a **conformal predictor** assigns each patient one of three outputs:

| Class | Meaning |
|-------|---------|
| `1` | Positive — prediction set contains only the positive class |
| `0` | Negative — prediction set contains only the negative class |
| `2` | Uncertain — prediction set contains both classes |
| `-1` | Empty prediction set — no class satisfies the condition |

Both models are trained with K-fold cross-validation and calibrated on a held-out set to guarantee coverage at the chosen significance level α.

## Features

Seven feature combinations are available, ranging from minimal (age + gender) to full clinical panels:

| Combination | Variables |
|-------------|-----------|
| Comb 1 | Age, Gender |
| Comb 2 | Anthropometrics + Blood pressure (7 vars) |
| Comb 3 | Comb 2 + Age + Gender |
| Comb 4 | Comb 3 + Triglycerides |
| Comb 5 | Comb 4 + Cholesterol + HbA1c |
| Comb 6 | Comb 4 + Cholesterol + Glucose |
| Comb 7 | Comb 4 + Cholesterol + Glucose + HbA1c |

## Project structure

```
app.py              Streamlit web app
train.py            Conformal predictor and main training pipeline
train_bc.py         K-fold CV loop for the classification model
train_rr.py         K-fold CV loop for the quantile regression model
models.py           Neural network architectures
losses.py           Custom loss functions (BCE, quantile)
metrics.py          Evaluation metrics
data.py             PyTorch Dataset and feature utilities
data_real.py        NHANES data loading and preprocessing
config.py           Dataset settings (file, target, survey weight, patient ID)
build_dataset.py    Builds the analysis CSV (NHANES III fixes, MetS label, survey weights)
generate_splits.py  Train/calibration/test split generation (+ outer CV folds)
evaluation.py       Survey-weighted metrics (class-specific), Youden threshold, AUC bootstrap
run_cv.py           Unified 5-fold CV evaluation: MLP vs logistic regression, XGBoost, rule
compare_alpha.py    Conformal alpha levels and uncertainty measures (coverage, set types, u_i)
tune_cv.py          Nested hyperparameter optimization of MLP and XGBoost (same budget)
utils.py            Shared utilities (device selection, epoch runner)
code/models/        Saved model bundles (.pt files)
```

## Installation

```bash
pip install -r requirements.txt
```

## Data preparation

1. Put the harmonized NHANES 1988-2018 adult file in `data/nhanes_with_metabolic_syndrome_adults.csv`.
2. Download the raw CDC fasting glucose and triglyceride files for 1999-2018 into `data/nhanes_raw/`
   (`LAB10AM`, `L10AM_B`, `L10AM_C`, `GLU_D`…`GLU_J`, `LAB13AM`, `L13AM_B`, `L13AM_C`, `TRIGLY_D`…`TRIGLY_J`, plus the
   2001-2002 biochemistry profile `L40_B`, `.xpt`) from
   `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<cycle start year>/DataFiles/<FILE>.xpt`.
3. Build the analysis dataset and the splits:

```bash
python build_dataset.py     # downloads NHANES III lab.dat; writes data/nhanes_metabolic_syndrome_analysis.csv
python generate_splits.py   # writes data/splits.npz (by SEQN_new)
python run_cv.py            # writes output_cv/ (per-fold metrics, mean ± SD, AUC comparisons)
```

`build_dataset.py` (i) replaces the NHANES III values that the harmonized file averages across sources
(e.g. fasting with 2-h OGTT glucose, primary with replicate exam; also 2001-2002 cholesterol `LBXSCH`) by the primary-exam values and recomputes
the MetS outcome, (ii) adds the combined 1988-2018 survey weights (`WT_FAST_COMB`, preferred; `WT_MEC_COMB`)
and design strata/PSU, and (iii) indexes rows by the unique `SEQN_new`. Survey weights are expansion
weights and must be used directly (never inverted).

## Running the app locally

```bash
streamlit run app.py
```

## Requirements

- Python 3.9+
- PyTorch
- scikit-learn
- NumPy
- pandas
- Streamlit
- torchmetrics
