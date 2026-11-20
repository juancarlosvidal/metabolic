"""
Generate and save train/test and CV fold splits based on SEQN_new (unique patient ID).
Run `python build_dataset.py` first, then this script, before any comparison notebook.
Only participants with outcome and survey weight are split. Splits are stratified on
the outcome and saved to data/splits.npz.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

from config import DATA_FILE, SPLITS_FILE, TARGET, WEIGHTS

RANDOM_STATE = 0
N_FOLDS = 5
FILE = DATA_FILE
OUTPUT = SPLITS_FILE

df = pd.read_csv(FILE, index_col=0, usecols=['SEQN_new', TARGET, WEIGHTS], low_memory=False)
assert df.index.is_unique, "patient ID must be unique"
df = df.dropna(subset=[TARGET, WEIGHTS])

seqn = df.index.to_numpy().astype(str)  # plain unicode array: loadable without pickle
y = df[TARGET].to_numpy()

# Stratified 80/20 train/test split
train_seqn, test_seqn, y_train, _ = train_test_split(
    seqn, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

# Stratified K-Fold on the training set
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_data = {}
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_seqn, y_train)):
    fold_data[f'fold_{fold_idx}_train'] = train_seqn[train_idx]
    fold_data[f'fold_{fold_idx}_val'] = train_seqn[val_idx]

# Outer K-fold CV over the whole analytic sample (used by run_cv.py): each outer training
# set is split 80/20 into inner train (model fitting) and inner validation (early
# stopping and threshold selection), so the outer test fold is never touched in training.
outer = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
for k, (tr_idx, te_idx) in enumerate(outer.split(seqn, y)):
    in_tr, in_val = train_test_split(
        seqn[tr_idx], test_size=0.20, stratify=y[tr_idx], random_state=RANDOM_STATE
    )
    fold_data[f'cv_{k}_train'] = in_tr
    fold_data[f'cv_{k}_val'] = in_val
    fold_data[f'cv_{k}_test'] = seqn[te_idx]

np.savez(OUTPUT, train_seqn=train_seqn, test_seqn=test_seqn, **fold_data)

print(f"Splits saved to {OUTPUT}")
print(f"  Total patients : {len(seqn)}")
print(f"  Train          : {len(train_seqn)}  (pos rate: {y_train.mean():.3f})")
print(f"  Test           : {len(test_seqn)}")
for fold_idx in range(N_FOLDS):
    nt = len(fold_data[f'fold_{fold_idx}_train'])
    nv = len(fold_data[f'fold_{fold_idx}_val'])
    print(f"  Fold {fold_idx}         : train={nt}, val={nv}")
for k in range(N_FOLDS):
    print(f"  Outer CV {k}     : train={len(fold_data[f'cv_{k}_train'])}, "
          f"val={len(fold_data[f'cv_{k}_val'])}, test={len(fold_data[f'cv_{k}_test'])}")
