"""
Table 1: outer 5-fold CV discrimination metrics (survey-weighted, mean +/- SD across folds).
Tuned MLP and tuned XGBoost from tune_cv.py (output_tuning/); logistic regression and the
clinical-criteria rule from run_cv.py (output_cv/). Output: output_tuning/table1.csv
"""
import pandas as pd

METRICS = ["auc", "sensitivity", "specificity", "ppv", "npv", "balanced_accuracy", "brier"]
tuned = pd.read_csv("output_tuning/tune_summary.csv")
base = pd.read_csv("output_cv/cv_summary.csv")
base = base[base["algo"].isin(["logreg", "rule"])]
tab = pd.concat([tuned, base], ignore_index=True)
tab["algo"] = tab["algo"].map({"mlp": "MLP (tuned)", "xgb": "XGBoost (tuned)",
                               "logreg": "Logistic regression", "rule": "Criteria rule"})
out = tab[["model", "algo"]].copy()
for m in METRICS:
    out[m] = ["—" if pd.isna(a) else f"{a:.3f} ± {s:.3f}"  # rule score is not a probability: no Brier
              for a, s in zip(tab[f"{m}_mean"], tab[f"{m}_std"])]
out = out.sort_values(["model", "algo"]).reset_index(drop=True)
out.to_csv("output_tuning/table1.csv", index=False)
pd.set_option("display.width", 250)
print(out.to_string(index=False))
