"""
Figure 1: where is the conformal predictor uncertain?

Inputs: code/conformal_ns{k}.csv (test split, written by code/conformal_ns.ipynb) and the
analysis dataset (survey weights, number of MetS criteria met).

Uncertainty index (log-probability units):
    u_i = min(s(x_i, 0), s(x_i, 1)) - q_alpha(x_i) + Q_{1-alpha},   s(x, k) = log P(y = k | x)
u_i >= 0 <=> both classes are in the 95% prediction set; larger u_i = more uncertain.

Axes of panels A-F show the 1st-99th percentile (triglycerides: 1st-98th).
Panels A-F: survey-weighted additive model (GAM, penalized cubic B-splines, smoothing by
GCV) u_i ~ sex + f(age) + f(BMI) + f(waist, by sex) + f(SBP) + f(DBP) + f(TG). Each panel
shows the estimated smooth f(x) (centered partial effect: change in u_i relative to the
average, holding the other predictors fixed) with a 95% pointwise band, and the clinical
cut-off of the harmonized MetS definition (AHA/NHLBI) or the BMI categories.
Panels G-H: weighted mean u_i and share of two-class prediction sets by the number of MetS
criteria met (borderline = 2-3 criteria).

Outputs (output_conformal/): figure1_M{k}.png/.pdf, figure1_by_criteria_M{k}.csv

Usage: python make_figure1.py [--model 3]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.genmod.families import Gaussian

from config import DATA_FILE, WEIGHTS

OUT_DIR = "output_conformal"
# predictor, label, clinical cut-offs [(value, text)], upper display limit (quantile)
SMOOTHS = [
    ("RIDAGEYR", "Age (years)", [], 1.0),
    ("BMXBMI", "BMI (kg/m²)", [(25, "25"), (30, "30")], 0.99),
    ("BMXWAIST", "Waist circumference (cm)", [(88, "88 ♀"), (102, "102 ♂")], 0.99),
    ("BPXSY1", "Systolic BP (mmHg)", [(130, "130")], 0.99),
    ("BPXDI1", "Diastolic BP (mmHg)", [(85, "85")], 0.99),
    ("LBXSTR", "Triglycerides (mg/dL)", [(150, "150")], 0.98),
]
C_MALE, C_FEMALE, C_ALL, C_THR = "#2b6cb0", "#c05621", "#2d3748", "#a0aec0"


def wmean_ci(v, w):
    """Survey-weighted mean with a normal-approximation 95% CI (Kish effective n)."""
    w = w / w.sum()
    m = np.sum(w * v)
    n_eff = 1 / np.sum(w ** 2)
    se = np.sqrt(np.sum(w * (v - m) ** 2) / n_eff)
    return m, m - 1.96 * se, m + 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(f"code/conformal_ns{args.model}.csv")
    extra = pd.read_csv(DATA_FILE, usecols=["SEQN_new", WEIGHTS, "metabolic_criteria_count", "RIAGENDR"],
                        index_col=0).loc[df["Seqn"]]
    df["w"] = extra[WEIGHTS].to_numpy() / extra[WEIGHTS].mean()
    df["criteria"] = extra["metabolic_criteria_count"].to_numpy()
    # Sex from the dataset (also for models without sex as a predictor): RIAGENDR 1 = male
    df["male"] = (extra["RIAGENDR"].to_numpy() == 1).astype(int)
    names = [s[0] for s in SMOOTHS if s[0] in df.columns]

    # ---- GAM: waist gets one smooth per sex (sex-specific clinical cut-off) ----
    # "by" smooth: rows of the other sex are fixed at this sex's median, so the smooth is
    # constant for them and that constant is absorbed by the sex term.
    sm_cols = [c for c in names if c != "BMXWAIST"]
    if "BMXWAIST" in names:
        med_m, med_f = df.BMXWAIST[df.male == 1].median(), df.BMXWAIST[df.male == 0].median()
        df["WAIST_M"] = np.where(df.male == 1, df.BMXWAIST, med_m)
        df["WAIST_F"] = np.where(df.male == 0, df.BMXWAIST, med_f)
        sm_cols += ["WAIST_M", "WAIST_F"]
    # Knots placed on the observed range of each variable (waist: within each sex)
    x_spline = df[sm_cols].to_numpy(float)
    bs = BSplines(x_spline, df=[8] * len(sm_cols), degree=[3] * len(sm_cols),
                  include_intercept=False)
    exog = pd.DataFrame({"const": 1.0, "male": df.male}, index=df.index)
    gam = GLMGam(df["u"].to_numpy(), exog=exog, smoother=bs, family=Gaussian(),
                 var_weights=df["w"].to_numpy())
    gam.scale, gam.scaletype = None, None  # statsmodels 0.14 bug: needed before select_penweight
    alpha_pen = gam.select_penweight(criterion="gcv")[0]
    res = GLMGam(df["u"].to_numpy(), exog=exog, smoother=bs, family=Gaussian(),
                 var_weights=df["w"].to_numpy(), alpha=alpha_pen).fit()

    def smooth(col, mask=None):
        """Centered partial effect of one smooth on its own observations, sorted."""
        i = sm_cols.index(col)
        rows = np.ones(len(df), bool) if mask is None else mask
        fx = res.partial_values(i, include_constant=False)
        x, f, se = x_spline[rows, i], fx[0][rows], fx[1][rows]
        f = f - np.average(f, weights=df["w"][rows])  # center on the (sub)population
        o = np.argsort(x)
        return x[o], f[o], se[o]

    # ---- by number of criteria ----
    rows = []
    for c in range(6):
        m = df.criteria == c
        if m.sum() == 0:
            continue
        mu, lo, hi = wmean_ci(df.u[m].to_numpy(), df.w[m].to_numpy())
        both, blo, bhi = wmean_ci((df.set_size[m] == 2).to_numpy(float), df.w[m].to_numpy())
        rows.append({"criteria": c, "n": int(m.sum()), "u_mean": mu, "u_lo": lo, "u_hi": hi,
                     "two_class_%": 100 * both, "two_class_lo": 100 * max(blo, 0.0),
                     "two_class_hi": 100 * min(bhi, 1.0)})
    crit = pd.DataFrame(rows)
    crit.to_csv(os.path.join(OUT_DIR, f"figure1_by_criteria_M{args.model}.csv"), index=False)

    # ---- plot ----
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), constrained_layout=True)
    letters = iter("ABCDEFGH")
    flat = axes.ravel()
    for ax, (col, label, cuts, qmax) in zip(flat, SMOOTHS):  # fixed panel per variable
        if col not in names:  # variable not used by this model
            ax.axis("off")
            next(letters)
            continue
        if col == "BMXWAIST":
            curves = [("WAIST_M", df.male == 1, C_MALE, "Men"),
                      ("WAIST_F", df.male == 0, C_FEMALE, "Women")]
        else:
            curves = [(col, None, C_ALL, None)]
        xmin, xmax = df[col].quantile(0.01), df[col].quantile(qmax)
        for c, mask, color, lab in curves:
            x, f, se = smooth(c, None if mask is None else mask.to_numpy())
            keep = (x >= xmin) & (x <= xmax)
            ax.plot(x[keep], f[keep], color=color, lw=1.6, label=lab)
            ax.fill_between(x[keep], (f - 1.96 * se)[keep], (f + 1.96 * se)[keep],
                            color=color, alpha=0.18, lw=0)
            ax.plot(x[keep], np.full(keep.sum(), ax.get_ylim()[0]), "|", color=color,
                    alpha=0.05, ms=4)
        for v, t in cuts:
            ax.axvline(v, color=C_THR, ls="--", lw=1)
            ax.annotate(t, (v, 1), xycoords=("data", "axes fraction"), ha="center",
                        va="bottom", fontsize=8, color="#4a5568")
        ax.axhline(0, color="#e2e8f0", lw=0.8, zorder=0)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel(label + (" (axis: 1st-98th pct.)" if qmax < 0.99 else ""))
        ax.set_ylabel("s(x): partial effect on uᵢ")
        if col == "BMXWAIST":
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_title(next(letters), loc="left", fontweight="bold")

    # G: mean u by criteria
    ax = flat[6]
    ax.errorbar(crit.criteria, crit.u_mean, yerr=[crit.u_mean - crit.u_lo, crit.u_hi - crit.u_mean],
                fmt="o-", color=C_ALL, capsize=3, ms=4)
    ax.axvspan(1.5, 3.5, color="#fefcbf", zorder=0)
    ax.axhline(0, color=C_THR, ls="--", lw=1)
    ax.annotate("both classes in set", (5.2, 0.15), fontsize=7.5, color="#4a5568", ha="right")
    ax.annotate("borderline", (2.5, 0.5), xycoords=("data", "axes fraction"), ha="center",
                fontsize=8, color="#975a16", rotation=90)
    ax.set_xlabel("Number of MetS criteria met (MetS ≥ 3)")
    ax.set_ylabel("Mean uᵢ (95% CI)")
    ax.set_xticks(range(6))
    ax.set_title(next(letters), loc="left", fontweight="bold")

    # H: share of two-class sets by criteria
    ax = flat[7]
    ax.bar(crit.criteria, crit["two_class_%"], color="#90cdf4", width=0.65,
           yerr=[crit["two_class_%"] - crit.two_class_lo, crit.two_class_hi - crit["two_class_%"]],
           capsize=3, ecolor="#4a5568")
    ax.axvspan(1.5, 3.5, color="#fefcbf", zorder=0)
    ax.set_xlabel("Number of MetS criteria met (MetS ≥ 3)")
    ax.set_ylabel("Two-class prediction sets (%)")
    ax.set_ylim(0, max(70, crit.two_class_hi.max() * 1.15))
    ax.annotate("borderline", (2.5, 0.95), xycoords=("data", "axes fraction"), ha="center",
                fontsize=8, color="#975a16")
    ax.set_xticks(range(6))
    ax.set_title(next(letters), loc="left", fontweight="bold")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"figure1_M{args.model}.{ext}"), dpi=300)
    print(crit.round(3).to_string(index=False))
    print(f"GCV penalty weights: {np.round(alpha_pen, 3)}")


if __name__ == "__main__":
    main()
