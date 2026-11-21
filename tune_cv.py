"""
Nested hyperparameter optimization of the MLP and XGBoost, same budget for both.

Uses the outer 5-fold CV of run_cv.py (data/splits.npz). In each outer fold:
  * N random configurations per algorithm are fitted on the inner train split and
    scored by survey-weighted AUC on the inner validation split (MLP early stopping and
    XGBoost early stopping also use the inner validation split);
  * the best configuration is evaluated once on the outer test fold, at the Youden
    threshold chosen on the inner validation split.
The outer test folds are never used for tuning, so the reported metrics are unbiased.

Outputs (output_tuning/), written after each model so partial runs are usable:
  tune_trials.csv        every configuration tried (inner validation AUC)
  tune_fold_metrics.csv  outer-test metrics of the selected configuration per fold
  tune_summary.csv       mean +/- SD across folds
  tune_oof_predictions.csv, tune_auc_comparison.csv (tuned MLP - tuned XGBoost, bootstrap CI)

Usage
  python tune_cv.py                               # all models, 40 configs, 10 workers
  python tune_cv.py --models M3 M5 --n-configs 40 --n-jobs 10
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

OUT_DIR = "output_tuning"

MLP_SPACE = {
    "hidden_sizes": [[32, 16, 8], [64, 32, 16], [128, 64, 32], [64, 64], [128, 128],
                     [256, 128, 64], [16, 8]],
    "dropout": [0.0, 0.1, 0.2, 0.4],
    "lr": [3e-3, 1e-3, 3e-4, 1e-4],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3, 1e-2],
    "batch_size": [32, 64, 128, 256],
}
XGB_SPACE = {
    "max_depth": [2, 3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 5, 10, 20],
    "reg_lambda": [0.0, 1.0, 5.0, 10.0],
}


def sample_configs(space, n, seed):
    rng = np.random.default_rng(seed)
    return [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(n)]


def _worker_setup():
    """Force CPU, single thread per worker (many workers run in parallel)."""
    import torch
    import models
    torch.set_num_threads(1)
    models.get_device = lambda: torch.device("cpu")


def fit_mlp_cfg(cfg, X_tr, y_tr, w_tr, X_val, y_val, w_val, seed):
    _worker_setup()
    from run_cv import fit_mlp
    predict, epochs = fit_mlp(X_tr, y_tr, w_tr, X_val, y_val, w_val, seed,
                              params={**cfg, "max_epochs": 300, "patience": 10})
    return predict, {"epochs": epochs}


def fit_xgb_cfg(cfg, X_tr, y_tr, w_tr, X_val, y_val, w_val, seed):
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=3000, early_stopping_rounds=50, eval_metric="logloss",
                      n_jobs=1, random_state=seed, **cfg)
    m.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_val, y_val)],
          sample_weight_eval_set=[w_val], verbose=False)
    return (lambda X: m.predict_proba(X)[:, 1]), {"trees": int(m.best_iteration) + 1}


FITTERS = {"mlp": (fit_mlp_cfg, MLP_SPACE), "xgb": (fit_xgb_cfg, XGB_SPACE)}
CONFIG_SEED = {"mlp": 11, "xgb": 22}  # fixed: same configurations in every run, fold and model


def trial(algo, cfg, X_tr, y_tr, w_tr, X_val, y_val, w_val, X_te, seed):
    """Fit one configuration; return inner-validation AUC and predictions."""
    from evaluation import weighted_metrics
    fit = FITTERS[algo][0]
    t0 = time.time()
    try:
        predict, info = fit(cfg, X_tr, y_tr, w_tr, X_val, y_val, w_val, seed)
        p_val, p_te = predict(X_val), predict(X_te)
        if not (np.all(np.isfinite(p_val)) and np.all(np.isfinite(p_te))):
            raise RuntimeError("non-finite predictions")
        auc_val = weighted_metrics(y_val, p_val, w_val, 0.5)["auc"]
    except Exception as e:  # a failed configuration is discarded, not fatal
        return {"auc_val": -np.inf, "p_val": None, "p_te": None,
                "info": {"error": str(e)[:200]}, "seconds": time.time() - t0}
    return {"auc_val": auc_val, "p_val": p_val, "p_te": p_te, "info": info,
            "seconds": time.time() - t0}


def main():
    from run_cv import (FEATURE_SETS, N_FOLDS, design_matrix, load_dataset, standardize, unit_mean)
    from config import ID, SPLITS_FILE, TARGET, WEIGHTS
    from evaluation import bootstrap_auc_diff, weighted_metrics, youden_threshold

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["M3", "M5", "M1", "M2", "M4", "M6", "M0"])
    ap.add_argument("--algos", nargs="+", default=["mlp", "xgb"])
    ap.add_argument("--n-configs", type=int, default=40)
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="subset of outer folds (testing)")
    ap.add_argument("--resume", action="store_true",
                    help="keep models already completed in output_tuning/ and run only the rest")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    data = load_dataset()
    splits = np.load(SPLITS_FILE)
    trials_rows, fold_rows, preds, comp = [], [], [], []
    done = set()
    if args.resume and os.path.exists(os.path.join(OUT_DIR, "tune_fold_metrics.csv")):
        f = pd.read_csv(os.path.join(OUT_DIR, "tune_fold_metrics.csv"))
        n_exp = N_FOLDS * len(args.algos)
        done = {m for m, g in f.groupby("model") if len(g) == n_exp}
        keep = lambda d: d[d["model"].isin(done)]
        fold_rows = keep(f).to_dict("records")
        trials_rows = keep(pd.read_csv(os.path.join(OUT_DIR, "tune_trials.csv"))).to_dict("records")
        preds = [keep(pd.read_csv(os.path.join(OUT_DIR, "tune_oof_predictions.csv")))]
        comp_file = os.path.join(OUT_DIR, "tune_auc_comparison.csv")
        if os.path.exists(comp_file):
            comp = keep(pd.read_csv(comp_file)).to_dict("records")
        print(f"Resuming: keeping completed models {sorted(done)}", flush=True)
    t_start = time.time()

    for mi, model_name in enumerate(args.models):
        if model_name in done:
            continue
        features = FEATURE_SETS[model_name]
        df = data.dropna(subset=features)
        X_all = design_matrix(df, features)
        y_all = df[TARGET].to_numpy().astype(int)
        w_all = df[WEIGHTS].to_numpy().astype(float)
        ids = df.index.to_numpy().astype(str)
        print(f"\n=== {model_name}: {len(features)} features, n={len(df)} "
              f"[{(time.time() - t_start) / 60:.0f} min elapsed]", flush=True)

        for k in (args.folds if args.folds is not None else range(N_FOLDS)):
            sel = {s: np.isin(ids, splits[f"cv_{k}_{s}"]) for s in ("train", "val", "test")}
            X_tr, X_val, X_te = standardize(X_all[sel["train"]], X_all[sel["val"]], X_all[sel["test"]])
            y_tr, y_val, y_te = (y_all[sel[s]] for s in ("train", "val", "test"))
            w_tr, w_val, w_te = (unit_mean(w_all[sel[s]]) for s in ("train", "val", "test"))

            for algo in args.algos:
                # Same configurations in every fold and model (seeded by algorithm only)
                configs = sample_configs(FITTERS[algo][1], args.n_configs, seed=CONFIG_SEED[algo])
                seed = 1000 * k + mi
                t0 = time.time()
                res = Parallel(n_jobs=args.n_jobs)(
                    delayed(trial)(algo, cfg, X_tr, y_tr, w_tr, X_val, y_val, w_val, X_te, seed)
                    for cfg in configs)
                for ci, (cfg, r) in enumerate(zip(configs, res)):
                    trials_rows.append({"model": model_name, "algo": algo, "fold": k, "config": ci,
                                        "params": json.dumps(cfg), "auc_val": r["auc_val"],
                                        "seconds": r["seconds"], **r["info"]})
                best = int(np.argmax([r["auc_val"] for r in res]))
                r = res[best]
                thr = youden_threshold(y_val, r["p_val"], w_val)
                m = weighted_metrics(y_te, r["p_te"], w_te, thr)
                fold_rows.append({"model": model_name, "algo": algo, "fold": k,
                                  "best_config": best, "best_params": json.dumps(configs[best]),
                                  "auc_val": r["auc_val"], **m})
                preds.append(pd.DataFrame({"model": model_name, "algo": algo, "fold": k,
                                           ID: ids[sel["test"]], "y": y_te,
                                           "w": w_all[sel["test"]], "p": r["p_te"]}))
                print(f"  fold {k} {algo}: best cfg {best} val AUC={r['auc_val']:.4f} "
                      f"test AUC={m['auc']:.4f} sens={m['sensitivity']:.3f} spec={m['specificity']:.3f} "
                      f"({time.time() - t0:.0f}s) {json.dumps(configs[best])}", flush=True)

        # Save after each model
        oof = pd.concat(preds, ignore_index=True)
        folds = pd.DataFrame(fold_rows)
        pd.DataFrame(trials_rows).to_csv(os.path.join(OUT_DIR, "tune_trials.csv"), index=False)
        folds.to_csv(os.path.join(OUT_DIR, "tune_fold_metrics.csv"), index=False)
        oof.to_csv(os.path.join(OUT_DIR, "tune_oof_predictions.csv"), index=False)
        metrics = ["auc", "sensitivity", "specificity", "ppv", "npv", "balanced_accuracy",
                   "accuracy", "f1", "brier", "log_loss", "threshold"]
        agg = folds.groupby(["model", "algo"], sort=False)[metrics].agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg.reset_index().to_csv(os.path.join(OUT_DIR, "tune_summary.csv"), index=False)

        if {"mlp", "xgb"} <= set(args.algos):
            o = oof[oof["model"] == model_name].pivot_table(index=ID, columns="algo", values="p")
            base = oof[(oof["model"] == model_name) & (oof["algo"] == "mlp")].set_index(ID)
            d, lo, hi = bootstrap_auc_diff(base["y"], o.loc[base.index, "mlp"],
                                           o.loc[base.index, "xgb"], base["w"], n_boot=args.n_boot)
            comp.append({"model": model_name, "comparison": "tuned mlp - tuned xgb",
                         "auc_diff": d, "ci_low": lo, "ci_high": hi})
            pd.DataFrame(comp).to_csv(os.path.join(OUT_DIR, "tune_auc_comparison.csv"), index=False)
            mm = folds[folds["model"] == model_name].groupby("algo")["auc"].agg(["mean", "std"])
            print(f"  {model_name} summary: " + ", ".join(
                f"{a} AUC {r['mean']:.4f} ± {r['std']:.4f}" for a, r in mm.iterrows())
                + f" | mlp - xgb = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)

    print(f"\nDone in {(time.time() - t_start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
