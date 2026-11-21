"""
Compare conformal miscoverage levels (alpha) and uncertainty measures for one model.

For each alpha the conformal pipeline is trained on the training split and applied to
the test split (data/splits.npz). Reported, all survey-weighted:
  * coverage and share of empty / single-class / two-class prediction sets;
  * for each measure (u: margin of the less likely class, h: margin of class 1,
    set size): correlation with P(MetS) and with the predictive entropy, mean value by
    number of MetS criteria met (borderline patients have 2-4), and classifier error
    rate in the top vs bottom quintile of the measure.

Usage
  python compare_alpha.py                     # model M3, alphas 0.05 0.10 0.20
  python compare_alpha.py --model M5 --alphas 0.05 0.1
"""
import argparse
import json
import logging
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

import train as T
from config import DATA_FILE, SPLITS_FILE, TARGET, WEIGHTS
from data_real import load_data
from run_cv import FEATURE_SETS

OUT_DIR = "output_conformal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="M3", choices=list(FEATURE_SETS))
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    logging.disable(logging.INFO)

    d = load_data(DATA_FILE, FEATURE_SETS[args.model], TARGET, WEIGHTS)
    s = np.load(SPLITS_FILE)
    tr = np.where(np.isin(d["seqn"], s["train_seqn"]))[0]
    te = np.where(np.isin(d["seqn"], s["test_seqn"]))[0]
    mk = lambda i: {k: d[k][i] for k in ["seqn", "x", "y", "w", "z"]}
    trd, ted = mk(tr), mk(te)
    sc = StandardScaler()
    trd["x"] = sc.fit_transform(trd["x"]).astype("float32")
    ted["x"] = sc.transform(ted["x"]).astype("float32")
    crit = pd.read_csv(DATA_FILE, usecols=["SEQN_new", "metabolic_criteria_count"], index_col=0) \
        .loc[ted["seqn"], "metabolic_criteria_count"].to_numpy()

    y, w = ted["y"].ravel().astype(int), ted["w"].ravel()

    def wavg(v, m=None):
        ww = w if m is None else w * m
        return float(np.sum(ww * v) / np.sum(ww))

    rows, by_crit = [], []
    for alpha in args.alphas:
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        p = T.train_conformance_inference(
            trd, n_folds=5, n_epochs=300, batch_size=64, learning_rate=1e-3, weight_decay=0.01,
            alpha=alpha, patience_classification=4, min_delta_classification=1e-4,
            patience_regression=4, min_delta_regression=1e-4, dropout=0.2,
            hidden_sizes_bc=[32, 16, 8], hidden_sizes_rr=[16, 8])
        ci, _ = p.classify({k: v for k, v in ted.items() if k != "y"})  # label-free
        cls, P = np.array(ci["ci"]), np.ravel(ci["p"])
        u, h, size = np.array(ci["u"]), np.array(ci["h"]), np.array(ci["set_size"])
        covered = np.where(size == 2, 1, np.where(size == 0, 0, (cls == y).astype(int)))
        err = ((P >= p.threshold).astype(int) != y).astype(float)
        Pc = np.clip(P, 1e-7, 1 - 1e-7)
        entropy = -(Pc * np.log(Pc) + (1 - Pc) * np.log(1 - Pc))

        row = {"model": args.model, "alpha": alpha, "threshold": p.threshold,
               "coverage_w": wavg(covered), "empty_%": 100 * wavg(size == 0),
               "single_%": 100 * wavg(size == 1), "both_%": 100 * wavg(size == 2)}
        for name, m in [("u", u), ("h", h), ("size", size)]:
            q = pd.qcut(pd.Series(m).rank(method="first"), 5, labels=False).to_numpy()
            row[f"{name}_corr_P"] = np.corrcoef(m, P)[0, 1]
            row[f"{name}_corr_entropy"] = np.corrcoef(m, entropy)[0, 1]
            row[f"{name}_err_top20%"] = 100 * wavg(err, q == 4)
            row[f"{name}_err_bottom20%"] = 100 * wavg(err, q == 0)
            for c in range(6):
                mm = crit == c
                if mm.any():
                    by_crit.append({"model": args.model, "alpha": alpha, "measure": name,
                                    "criteria": c, "n": int(mm.sum()), "mean": wavg(m, mm)})
        rows.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}),
              flush=True)

    summary = pd.DataFrame(rows)
    crit_tab = pd.DataFrame(by_crit)
    summary.to_csv(os.path.join(OUT_DIR, f"alpha_summary_{args.model}.csv"), index=False)
    crit_tab.to_csv(os.path.join(OUT_DIR, f"alpha_by_criteria_{args.model}.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n" + summary.round(3).T.to_string())
    print("\n" + crit_tab.pivot_table(index=["measure", "alpha"], columns="criteria",
                                      values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
