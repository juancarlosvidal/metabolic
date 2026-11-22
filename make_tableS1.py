"""
Supplementary Table S1: uncertainty of the conformal predictor by number of MetS criteria
met, for all predictor sets (test partition).

Input: output_conformal/figure1_by_criteria_M{k}.csv (written by make_figure1.py).
Output: output_conformal/tableS1.csv and tableS1_rows.tex (LaTeX rows: two-class
prediction sets, % (95% CI), and mean u_i, by number of criteria met).
"""
import os

import pandas as pd

OUT = "output_conformal"
DESC = {"M0": "Age, sex", "M1": "Anthropometry, BP, pulse", "M2": "M1 + age, sex",
        "M3": "M2 + TG", "M4": "M3 + TC, HbA1c", "M5": "M3 + TC, glucose",
        "M6": "M3 + TC, glucose, HbA1c"}

frames = []
for k in range(7):
    f = os.path.join(OUT, f"figure1_by_criteria_M{k}.csv")
    d = pd.read_csv(f)
    d.insert(0, "model", f"M{k}")
    frames.append(d)
tab = pd.concat(frames, ignore_index=True)
tab.to_csv(os.path.join(OUT, "tableS1.csv"), index=False)

lines = []
for m, g in tab.groupby("model"):
    g = g.set_index("criteria")
    two = [f"{g.loc[c, 'two_class_%']:.0f} ({g.loc[c, 'two_class_lo']:.0f}--{g.loc[c, 'two_class_hi']:.0f})"
           if c in g.index else "---" for c in range(6)]
    u = [f"{g.loc[c, 'u_mean']:.2f}" if c in g.index else "---" for c in range(6)]
    lines.append(f"{m} & {DESC[m]} & Two-class sets, \\% & " + " & ".join(two) + " \\\\")
    lines.append(f" &  & Mean $u_i$ & " + " & ".join(u) + " \\\\")
    lines.append("\\addlinespace")
with open(os.path.join(OUT, "tableS1_rows.tex"), "w") as f:
    f.write("\n".join(lines[:-1]) + "\n")
print(tab.pivot_table(index="model", columns="criteria", values="two_class_%").round(1))
