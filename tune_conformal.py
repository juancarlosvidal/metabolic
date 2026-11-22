"""
Hyperparameter selection for the classifier of the conformal pipeline, without leakage.

The conformal pipeline (code/conformal_ns.ipynb) is trained on the 80% training partition
of data/splits.npz (train_seqn) and evaluated on the 20% test partition (test_seqn). Its
classifier configuration must therefore be chosen using the training partition only.

This script evaluates the same 40 MLP configurations as tune_cv.py on the 5 folds of the
training partition (fold_{k}_train / fold_{k}_val): each configuration is fitted on
fold_k_train (early stopping on fold_k_val) and scored by survey-weighted AUC on
fold_k_val. The selected configuration is the one with the highest mean AUC across all
predictor sets and folds (one configuration for all models). test_seqn is never read.

Outputs (output_tuning/): conformal_trials.csv, conformal_config_ranking.csv

Usage: python tune_conformal.py [--n-jobs 10]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tune_cv import CONFIG_SEED, MLP_SPACE, OUT_DIR, sample_configs, trial


def main():
    from config import SPLITS_FILE, TARGET, WEIGHTS
    from run_cv import FEATURE_SETS, design_matrix, load_dataset, standardize, unit_mean

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(FEATURE_SETS))
    ap.add_argument("--n-configs", type=int, default=40)
    ap.add_argument("--n-jobs", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    data = load_dataset()
    splits = np.load(SPLITS_FILE)
    train_ids = set(splits["train_seqn"])
    configs = sample_configs(MLP_SPACE, args.n_configs, seed=CONFIG_SEED["mlp"])
    rows, t_start = [], time.time()

    for mi, model_name in enumerate(args.models):
        features = FEATURE_SETS[model_name]
        df = data.dropna(subset=features)
        ids = df.index.to_numpy().astype(str)
        X_all = design_matrix(df, features)
        y_all = df[TARGET].to_numpy().astype(int)
        w_all = df[WEIGHTS].to_numpy().astype(float)
        print(f"\n=== {model_name} [{(time.time() - t_start) / 60:.0f} min elapsed]", flush=True)
        for k in range(5):
            tr = np.isin(ids, splits[f"fold_{k}_train"])
            va = np.isin(ids, splits[f"fold_{k}_val"])
            assert set(ids[tr | va]) <= train_ids  # never touches the test partition
            X_tr, X_va = standardize(X_all[tr], X_all[va])
            y_tr, y_va = y_all[tr], y_all[va]
            w_tr, w_va = unit_mean(w_all[tr]), unit_mean(w_all[va])
            seed = 1000 * k + mi
            res = Parallel(n_jobs=args.n_jobs)(
                delayed(trial)("mlp", cfg, X_tr, y_tr, w_tr, X_va, y_va, w_va, X_va, seed)
                for cfg in configs)
            for ci, (cfg, r) in enumerate(zip(configs, res)):
                rows.append({"model": model_name, "fold": k, "config": ci,
                             "params": json.dumps(cfg), "auc_val": r["auc_val"],
                             "seconds": r["seconds"], **r["info"]})
            best = int(np.argmax([r["auc_val"] for r in res]))
            print(f"  fold {k}: best cfg {best} AUC={res[best]['auc_val']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "conformal_trials.csv"), index=False)

    t = pd.DataFrame(rows)
    t["auc_val"] = t["auc_val"].replace(-np.inf, np.nan)
    rank = (t.groupby(["config", "params"])["auc_val"]
            .agg(mean_auc="mean", n_ok="count").reset_index()
            .sort_values("mean_auc", ascending=False))
    rank.to_csv(os.path.join(OUT_DIR, "conformal_config_ranking.csv"), index=False)
    print("\nTop configurations (mean validation AUC across models and folds):")
    print(rank.head(5).to_string(index=False))
    print(f"\nSelected: {rank.iloc[0]['params']}")
    print(f"Done in {(time.time() - t_start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
