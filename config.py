"""Shared dataset settings. Build the CSV with `python build_dataset.py`."""
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(_ROOT, "data", "nhanes_metabolic_syndrome_analysis.csv")  # indexed by SEQN_new
SPLITS_FILE = os.path.join(_ROOT, "data", "splits.npz")
TARGET = "metabolic_syndrome"   # recomputed with NHANES III primary-exam values
WEIGHTS = "WT_FAST_COMB"        # combined 1988-2018 fasting-subsample weight
ID = "SEQN_new"                 # unique across NHANES III ("I-") and 1999-2018 ("C-")
