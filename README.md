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
| `-1` | Uncertain — empty prediction set |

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
generate_splits.py  Train/calibration/test split generation
utils.py            Shared utilities (device selection, epoch runner)
code/models/        Saved model bundles (.pt files)
```

## Installation

```bash
pip install -r requirements.txt
```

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
