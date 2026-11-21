"""
Unified, survey-weighted cross-validated evaluation of the seven feature sets (M0-M6).

Protocol (identical for every algorithm):
  * Outer 5-fold stratified CV over the analytic sample (folds in data/splits.npz,
    by SEQN_new). Metrics are computed on each outer test fold; mean and SD across
    folds are reported.
  * Inside each outer training set, an 80/20 inner split: models are fitted on the
    inner train part; the inner validation part is used for MLP early stopping and to
    choose the Youden-optimal threshold. The outer test fold is never used in training.
  * Survey weights (config.WEIGHTS) are used in model fitting and in every metric.

Algorithms
  mlp    survey-weighted MLP (same architecture/loss as the paper's classifier)
  logreg survey-weighted logistic regression
  xgb    survey-weighted gradient boosting
  rule   number of MetS criteria computable from the model's own inputs
         (waist + BP from M2, + triglycerides from M3, + glucose in M5/M6); measures
         what the models add beyond applying the diagnostic thresholds themselves.

Outputs (output_cv/): per-fold metrics, out-of-fold predictions, summary (mean +/- SD)
and pooled out-of-fold AUC differences vs the MLP with paired bootstrap 95% CIs.

Usage
  python run_cv.py                       # all models and algorithms
  python run_cv.py --models M3 --algos mlp logreg --n-boot 200
"""
import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from config import DATA_FILE, ID, SPLITS_FILE, TARGET, WEIGHTS
from evaluation import bootstrap_auc_diff, weighted_metrics, youden_threshold
from losses import CustomBCELoss
from models import BinaryClassificationModel

OUT_DIR = "output_cv"
N_FOLDS = 5

ANTHRO_BP = ["BMXHT", "BMXWT", "BMXBMI", "BMXWAIST", "BPXDI1", "BPXSY1", "BPXPLS"]
DEMO = ["RIDAGEYR", "RIAGENDR"]
FEATURE_SETS = {
    "M0": DEMO,
    "M1": ANTHRO_BP,
    "M2": DEMO + ANTHRO_BP,
    "M3": DEMO + ANTHRO_BP + ["LBXSTR"],
    "M4": DEMO + ANTHRO_BP + ["LBXSCH", "LBXSTR", "LBXGH"],
    "M5": DEMO + ANTHRO_BP + ["LBXSCH", "LBXSTR", "LBXGLU"],
    "M6": DEMO + ANTHRO_BP + ["LBXSCH", "LBXSTR", "LBXGLU", "LBXGH"],
}

MLP_PARAMS = dict(hidden_sizes=[32, 16, 8], dropout=0.2, lr=1e-3, weight_decay=0.01,
                  batch_size=64, max_epochs=300, patience=10, min_delta=1e-4)


# --------------------------------------------------------------------------- data

def load_dataset():
    cols = sorted({c for f in FEATURE_SETS.values() for c in f} | {ID, TARGET, WEIGHTS})
    df = pd.read_csv(DATA_FILE, usecols=cols, low_memory=False).set_index(ID)
    return df.dropna(subset=[TARGET, WEIGHTS])


def design_matrix(df, features):
    """Numeric features plus a male indicator (RIAGENDR 1 = male)."""
    X = df[features].copy()
    if "RIAGENDR" in X:
        X["RIAGENDR"] = (X["RIAGENDR"] == 1).astype(float)
    return X.to_numpy(dtype="float32")


def standardize(X_fit, *others):
    mu, sd = X_fit.mean(axis=0), X_fit.std(axis=0)
    sd[sd == 0] = 1.0
    return [(X - mu) / sd for X in (X_fit,) + others]


def unit_mean(w):
    """Rescale weights to mean 1 so their scale does not interact with regularization."""
    return w / w.mean()


# --------------------------------------------------------------------------- models

def fit_mlp(X_tr, y_tr, w_tr, X_val, y_val, w_val, seed, params=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    P = {**MLP_PARAMS, **(params or {})}
    model = BinaryClassificationModel(input_size=X_tr.shape[1], output_size=1,
                                      dropout=P["dropout"], hidden_sizes=P["hidden_sizes"]).to("cpu")
    criterion = CustomBCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    Xt, yt, wt = (torch.from_numpy(a.astype("float32")).reshape(len(a), -1) for a in (X_tr, y_tr, w_tr))
    Xv = torch.from_numpy(X_val.astype("float32"))
    best, best_loss, bad, n = None, np.inf, 0, len(Xt)
    for epoch in range(P["max_epochs"]):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, P["batch_size"]):
            idx = perm[i:i + P["batch_size"]]
            opt.zero_grad()
            loss = criterion(model(Xt[idx]), yt[idx], wt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xv).numpy().ravel()
        if not np.all(np.isfinite(pv)):  # training diverged: keep the best model so far
            break
        val_loss = weighted_metrics(y_val, pv, w_val, 0.5)["log_loss"]
        if val_loss < best_loss - P["min_delta"]:
            best, best_loss, bad = copy.deepcopy(model), val_loss, 0
        else:
            bad += 1
            if bad >= P["patience"]:
                break

    if best is None:
        raise RuntimeError("MLP training diverged in the first epoch")

    def predict(X):
        with torch.no_grad():
            return best(torch.from_numpy(X.astype("float32"))).numpy().ravel()
    return predict, epoch + 1


def fit_logreg(X_tr, y_tr, w_tr, seed):
    m = LogisticRegression(max_iter=5000, C=1.0, random_state=seed)
    m.fit(X_tr, y_tr, sample_weight=w_tr)
    return lambda X: m.predict_proba(X)[:, 1]


def fit_xgb(X_tr, y_tr, w_tr, seed):
    m = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.8,
                      colsample_bytree=0.8, n_jobs=4, random_state=seed, eval_metric="logloss")
    m.fit(X_tr, y_tr, sample_weight=w_tr)
    return lambda X: m.predict_proba(X)[:, 1]


def rule_score(df, features):
    """Count of MetS criteria computable from the model inputs (None if < 2 criteria)."""
    if "RIAGENDR" not in features or "BMXWAIST" not in features:
        return None
    male = df["RIAGENDR"] == 1
    score = (df["BMXWAIST"] > np.where(male, 102, 88)).astype(float)
    score += ((df["BPXSY1"] >= 130) | (df["BPXDI1"] >= 85)).astype(float)
    if "LBXSTR" in features:
        score += (df["LBXSTR"] >= 150).astype(float)
    if "LBXGLU" in features:
        score += (df["LBXGLU"] >= 100).astype(float)
    return score.to_numpy()


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(FEATURE_SETS))
    ap.add_argument("--algos", nargs="+", default=["mlp", "logreg", "xgb", "rule"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(4)
    data = load_dataset()
    splits = np.load(SPLITS_FILE)

    fold_rows, preds = [], []
    for mi, model_name in enumerate(args.models):
        features = FEATURE_SETS[model_name]
        df = data.dropna(subset=features)
        X_all = design_matrix(df, features)
        y_all = df[TARGET].to_numpy().astype(int)
        w_all = df[WEIGHTS].to_numpy().astype(float)
        rule_all = rule_score(df, features)
        ids = df.index.to_numpy().astype(str)
        print(f"\n=== {model_name}: {len(features)} features, n={len(df)}")

        for k in range(N_FOLDS):
            sel = {s: np.isin(ids, splits[f"cv_{k}_{s}"]) for s in ("train", "val", "test")}
            X_tr, X_val, X_te = standardize(X_all[sel["train"]], X_all[sel["val"]], X_all[sel["test"]])
            y_tr, y_val, y_te = (y_all[sel[s]] for s in ("train", "val", "test"))
            w_tr, w_val, w_te = (unit_mean(w_all[sel[s]]) for s in ("train", "val", "test"))
            seed = 1000 * k + mi

            for algo in args.algos:
                t0, info = time.time(), ""
                if algo == "mlp":
                    predict, epochs = fit_mlp(X_tr, y_tr, w_tr, X_val, y_val, w_val, seed)
                    info = f"epochs={epochs}"
                elif algo == "logreg":
                    predict = fit_logreg(X_tr, y_tr, w_tr, seed)
                elif algo == "xgb":
                    predict = fit_xgb(X_tr, y_tr, w_tr, seed)
                elif algo == "rule":
                    if rule_all is None:
                        continue
                    lookup = {s: rule_all[sel[s]] for s in ("val", "test")}
                    predict = None
                else:
                    raise ValueError(algo)

                if algo == "rule":
                    p_val, p_te = lookup["val"], lookup["test"]
                else:
                    p_val, p_te = predict(X_val), predict(X_te)
                thr = youden_threshold(y_val, p_val, w_val)
                m = weighted_metrics(y_te, p_te, w_te, thr)
                if algo == "rule":  # a criteria count is not a probability
                    m["brier"] = m["log_loss"] = np.nan
                fold_rows.append({"model": model_name, "algo": algo, "fold": k,
                                  "n_test": int(sel["test"].sum()), **m})
                preds.append(pd.DataFrame({"model": model_name, "algo": algo, "fold": k,
                                           ID: ids[sel["test"]], "y": y_te,
                                           "w": w_all[sel["test"]], "p": p_te}))
                print(f"  fold {k} {algo:6s} AUC={m['auc']:.4f} sens={m['sensitivity']:.3f} "
                      f"spec={m['specificity']:.3f} thr={thr:.3f} {info} ({time.time() - t0:.0f}s)")

    folds = pd.DataFrame(fold_rows)
    oof = pd.concat(preds, ignore_index=True)
    folds.to_csv(os.path.join(OUT_DIR, "cv_fold_metrics.csv"), index=False)
    oof.to_csv(os.path.join(OUT_DIR, "cv_oof_predictions.csv"), index=False)

    metrics = ["auc", "sensitivity", "specificity", "ppv", "npv", "balanced_accuracy",
               "accuracy", "f1", "brier", "log_loss", "threshold"]
    agg = folds.groupby(["model", "algo"], sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(os.path.join(OUT_DIR, "cv_summary.csv"), index=False)

    # Pooled out-of-fold AUC difference vs the MLP (paired bootstrap)
    comp = []
    if "mlp" in args.algos:
        for model_name in args.models:
            o = oof[oof["model"] == model_name].pivot_table(index=ID, columns="algo", values="p")
            base = oof[(oof["model"] == model_name) & (oof["algo"] == "mlp")].set_index(ID)
            for algo in [a for a in args.algos if a != "mlp" and a in o]:
                d, lo, hi = bootstrap_auc_diff(base["y"], o.loc[base.index, "mlp"],
                                               o.loc[base.index, algo], base["w"],
                                               n_boot=args.n_boot)
                comp.append({"model": model_name, "comparison": f"mlp - {algo}",
                             "auc_diff": d, "ci_low": lo, "ci_high": hi})
        pd.DataFrame(comp).to_csv(os.path.join(OUT_DIR, "cv_auc_comparison.csv"), index=False)

    pd.set_option("display.width", 200)
    show = agg[["model", "algo"]].copy()
    for m in ["auc", "sensitivity", "specificity", "ppv", "npv", "balanced_accuracy", "brier"]:
        show[m] = agg[f"{m}_mean"].map("{:.3f}".format) + " ± " + agg[f"{m}_std"].map("{:.3f}".format)
    print("\n" + show.to_string(index=False))
    if comp:
        print("\n" + pd.DataFrame(comp).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
