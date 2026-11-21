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

# ---- LaTeX rows (best AUC per model in bold) ----
import numpy as np

ORDER = {"MLP (tuned)": 0, "XGBoost (tuned)": 1, "Logistic regression": 2, "Criteria rule": 3}
LATEX_NAME = {"MLP (tuned)": "Neural network", "XGBoost (tuned)": "XGBoost",
              "Logistic regression": "Logistic regression", "Criteria rule": "Criteria rule"}
DESC = {"M0": "Age, sex", "M1": "Anthropometry, BP, pulse", "M2": "M1 + age, sex",
        "M3": "M2 + TG", "M4": "M3 + TC, HbA1c", "M5": "M3 + TC, glucose",
        "M6": "M3 + TC, glucose, HbA1c"}
lines = []
for m, g in tab.groupby("model"):
    g = g.sort_values("algo", key=lambda s: s.map(ORDER))
    best = g["auc_mean"].max()
    for j, (_, r) in enumerate(g.iterrows()):
        cells = []
        for k in METRICS:
            mu, sd = r[f"{k}_mean"], r[f"{k}_std"]
            c = "---" if pd.isna(mu) else f"{mu:.3f} $\\pm$ {sd:.3f}"
            if k == "auc" and round(mu, 3) == round(best, 3):  # ties at 3 decimals both bold
                c = "\\textbf{" + c + "}"
            cells.append(c)
        lines.append(f"{m if j == 0 else ''} & {DESC[m] if j == 0 else ''} & "
                     f"{LATEX_NAME[r['algo']]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
with open("output_tuning/table1_rows.tex", "w") as f:
    f.write("\n".join(lines[:-1]) + "\n")

# ---- Paired bootstrap: tuned neural network vs logistic regression and criteria rule ----
from evaluation import bootstrap_auc_diff

t = pd.read_csv("output_tuning/tune_oof_predictions.csv")
c = pd.read_csv("output_cv/cv_oof_predictions.csv")
rows = []
for m in sorted(t["model"].unique()):
    nn = t[(t["model"] == m) & (t["algo"] == "mlp")].set_index("SEQN_new")
    for algo in ["logreg", "rule"]:
        o = c[(c["model"] == m) & (c["algo"] == algo)].set_index("SEQN_new")
        if o.empty:
            continue
        o = o.loc[nn.index]
        d, lo, hi = bootstrap_auc_diff(nn["y"], nn["p"], o["p"], nn["w"], n_boot=1000)
        rows.append({"model": m, "comparison": f"tuned mlp - {algo}",
                     "auc_diff": d, "ci_low": lo, "ci_high": hi})
pd.DataFrame(rows).to_csv("output_tuning/tune_auc_vs_baselines.csv", index=False)

# ---- Portrait LaTeX version: model as group header, SD in parentheses ----
SHORT = {"MLP (tuned)": "NN", "XGBoost (tuned)": "XGB", "Logistic regression": "LR",
         "Criteria rule": "Rule"}
NCOL = 1 + len(METRICS)
lines = []
for m, g in tab.groupby("model"):
    g = g.sort_values("algo", key=lambda s: s.map(ORDER))
    best = round(g["auc_mean"].max(), 3)
    if lines:
        lines.append("\\addlinespace")
    lines.append(f"\\multicolumn{{{NCOL}}}{{l}}{{\\textit{{{m}: {DESC[m]}}}}} \\\\")
    for _, r in g.iterrows():
        cells = []
        for k in METRICS:
            mu, sd = r[f"{k}_mean"], r[f"{k}_std"]
            c = "---" if pd.isna(mu) else f"{mu:.3f} ({sd:.3f})"
            if k == "auc" and round(mu, 3) == best:
                c = "\\textbf{" + c + "}"
            cells.append(c)
        lines.append(f"\\quad {SHORT[r['algo']]} & " + " & ".join(cells) + " \\\\")
with open("output_tuning/table1_portrait_rows.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
