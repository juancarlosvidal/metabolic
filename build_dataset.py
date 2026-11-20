"""
Build the analysis dataset from the harmonized NHANES 1988-2018 file:

1. NHANES III values. The harmonized file stores each NHANES III source variable with a
   numeric suffix (e.g. LBXGLU1 = plasma glucose G1P, LBXGLU2 = 2-h OGTT glucose G2P,
   BMXWAIST2 = replicate-exam waist) and fills the unsuffixed column with the ROW MEAN of
   those sources. Verified against the raw CDC files: suffix 1 is exactly the primary MEC
   exam value for every variable used here. This script replaces the unsuffixed NHANES III
   values with suffix 1 and recomputes the MetS outcome. 1999-2018 values are unchanged
   (verified identical to the raw CDC fasting files).
2. Survey design: adds NHANES III weights/strata/PSU and builds combined 1988-2018 weights.
3. Unique ID: SEQN collides between NHANES III and 1999-2018, so the output is indexed by
   SEQN_new ("I-<SEQN>" / "C-<SEQN>").

The harmonized file has no examination weight for NHANES III (1988-1994), so those
participants were silently dropped by `data_real.load_data`. This script downloads the
public NHANES III laboratory file from the CDC (it carries the design variables),
merges it by SEQN (`SEQN_new == "I-<SEQN>"`), validates the merge against laboratory
values already present in the harmonized file, and writes an augmented CSV.

New columns
-----------
WTPFEX6       NHANES III MEC-examined sample final weight (6-year).
WTPFSD6       NHANES III morning (fasting) subsample weight, kept for sensitivity analyses.
WT_MEC_COMB   Combined MEC weight for 1988-2018. Base weights: WTPFEX6 (NHANES III),
              WTMEC4YR (1999-2002), WTMEC2YR (2003-2018). Each survey cycle is then
              rescaled so that its total equals its share of calendar years
              (NHANES III 6/26, each 2-year continuous cycle 2/26), preserving relative
              weights within the cycle. This compensates for the analytic sample being
              the fasting subsample in 1999-2018 (fasting subsample weights are not in
              the harmonized file for 2003-2018).
              It is a population-size weight (expansion weight): use it directly, never 1/w.
WT_FAST_COMB  Combined fasting-subsample weight (preferred for the MetS outcome):
                NHANES III: WTPFSD6 * 6/26 (morning session; afternoon examinees excluded)
                1999-2002:  WTSAF4YR * 4/26
                2003-2018:  WTSAF2YR * 2/26
              Fasting weights for 1999-2018 come from the raw CDC files in data/nhanes_raw/.
STRATA_COMB   Design stratum, unique across survey periods (NHANES III strata offset by 1000).
PSU_COMB      Design PSU (nested within STRATA_COMB).

Usage
-----
    python build_survey_weights.py
"""
import os
import urllib.request

import numpy as np
import pandas as pd

DATA_DIR = "./data"
NH3_DIR = os.path.join(DATA_DIR, "nhanes3")
NH3_URL = "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/lab.dat"
NH3_FILE = os.path.join(NH3_DIR, "lab.dat")
INPUT = os.path.join(DATA_DIR, "nhanes_with_metabolic_syndrome_adults.csv")
OUTPUT = os.path.join(DATA_DIR, "nhanes_metabolic_syndrome_analysis.csv")

# Harmonized column -> NHANES III primary-exam column (suffix 1), all verified vs CDC raw.
NH3_PRIMARY = {
    "BMXHT": "BMXHT1", "BMXWT": "BMXWT1", "BMXBMI": "BMXBMI1", "BMXWAIST": "BMXWAIST1",
    "BPXSY1": "BPXSY11", "BPXDI1": "BPXDI11", "BPXPLS": "BPXPLS1",
    "LBXTR": "LBXTR1", "LBDHDD": "LBDHDD1", "LBXGLU": "LBXGLU1",
    "LBXSTR": "LBXSTR1", "LBXSCH": "LBXSCH1", "LBXGH": "LBXGH1",
}
# Continuous NHANES columns averaged with a repeat exam (only LBXSCH in 2001-2002;
# LBXSCH1 verified equal to L40_B, LBXSCH2 equal to the second-exam file L40_2_B).
CONT_PRIMARY = {"LBXSCH": "LBXSCH1"}

YEARS_NH3, YEARS_TOTAL = 6, 26  # 1988-1994 + 1999-2018

# Raw continuous-NHANES fasting files (download from the CDC into data/nhanes_raw/).
# They carry the fasting subsample weight and are used to validate LBXGLU / LBXTR.
RAW_DIR = os.path.join(DATA_DIR, "nhanes_raw")
FASTING_FILES = {  # SDDSRVYR: (glucose file, triglycerides file)
    1: ("LAB10AM", "LAB13AM"), 2: ("L10AM_B", "L13AM_B"), 3: ("L10AM_C", "L13AM_C"),
    4: ("GLU_D", "TRIGLY_D"), 5: ("GLU_E", "TRIGLY_E"), 6: ("GLU_F", "TRIGLY_F"),
    7: ("GLU_G", "TRIGLY_G"), 8: ("GLU_H", "TRIGLY_H"), 9: ("GLU_I", "TRIGLY_I"),
    10: ("GLU_J", "TRIGLY_J"),
}

# Fixed-width layout of lab.dat (1-based inclusive columns, from lab.sas).
NH3_COLSPECS = {
    "SEQN": (1, 5),
    "HSSEX": (15, 15),
    "HSAGEIR": (16, 17),
    "SDPPSU6": (41, 41),
    "SDPSTRA6": (42, 43),
    "WTPFEX6": (59, 67),
    "WTPFSD6": (95, 103),
    "TGP": (1606, 1609),   # serum triglycerides, lipid panel (validation only)
    "G1P": (1866, 1870),   # plasma glucose, first draw (validation only)
}


def load_nhanes3():
    """Download (if needed) and parse the NHANES III laboratory file."""
    if not os.path.exists(NH3_FILE):
        os.makedirs(NH3_DIR, exist_ok=True)
        print(f"Downloading {NH3_URL}")
        urllib.request.urlretrieve(NH3_URL, NH3_FILE)
    names = list(NH3_COLSPECS)
    colspecs = [(a - 1, b) for a, b in NH3_COLSPECS.values()]
    nh3 = pd.read_fwf(NH3_FILE, colspecs=colspecs, names=names, header=None, dtype=str)
    nh3 = nh3.apply(lambda s: pd.to_numeric(s.str.strip(), errors="coerce"))
    # NHANES III "blank but applicable" codes
    nh3.loc[nh3["TGP"] >= 8888, "TGP"] = np.nan
    nh3.loc[nh3["G1P"] >= 8888, "G1P"] = np.nan
    nh3["SEQN_new"] = "I-" + nh3["SEQN"].astype(int).astype(str)
    return nh3


def mets_criteria(df):
    """Number of AHA/NHLBI harmonized MetS criteria (Alberti 2009, without drug treatment).

    Returns NaN when any component is missing."""
    male = df["RIAGENDR"] == 1
    comps = pd.DataFrame({
        "waist": df["BMXWAIST"] > np.where(male, 102, 88),
        "tg": df["LBXTR"] >= 150,
        "hdl": df["LBDHDD"] < np.where(male, 40, 50),
        "bp": (df["BPXSY1"] >= 130) | (df["BPXDI1"] >= 85),
        "glu": df["LBXGLU"] >= 100,
    }).astype(float)
    needed = ["BMXWAIST", "LBXTR", "LBDHDD", "LBXGLU"]
    missing = df[needed].isna().any(axis=1) | (df["BPXSY1"].isna() & df["BPXDI1"].isna())
    count = comps.sum(axis=1)
    count[missing] = np.nan
    return count


def fix_nhanes3_values(df):
    """Replace values averaged with repeat exams by primary-exam values and recompute MetS."""
    is_nh3 = df["SDDSRVYR_x"] == -1
    before = mets_criteria(df)
    assert (before == df["metabolic_criteria_count"]).all(), "cannot reproduce original MetS label"
    df["metabolic_syndrome_harmonized"] = df["metabolic_syndrome"]
    for col, src in NH3_PRIMARY.items():
        changed = (is_nh3 & ((df[col] - df[src]).abs() > 1e-6)).sum()
        df.loc[is_nh3, col] = df.loc[is_nh3, src]
        print(f"  NHANES III {col:9s} <- {src:10s} values changed: {changed}")
    # 2001-2002: LBXSCH averages the primary exam (L40_B, LBXSCH1) with the second exam of a
    # ~500-person repeat subsample (L40_2_B, LBXSCH2). Use the primary exam.
    for col, src in CONT_PRIMARY.items():
        sel = (~is_nh3) & df[src].notna()
        changed = (sel & ((df[col] - df[src]).abs() > 1e-6)).sum()
        df.loc[sel, col] = df.loc[sel, src]
        print(f"  1999-2018  {col:9s} <- {src:10s} values changed: {changed}")
    count = mets_criteria(df)
    df["metabolic_criteria_count"] = count
    df["metabolic_syndrome"] = (count >= 3).astype(float).where(count.notna())
    flips = (df["metabolic_syndrome"] != df["metabolic_syndrome_harmonized"]) & count.notna()
    print(f"  MetS label changes: {flips.sum()} (all NHANES III: {flips[is_nh3].sum() == flips.sum()}),"
          f" 1->0: {(flips & (df['metabolic_syndrome_harmonized'] == 1)).sum()},"
          f" 0->1: {(flips & (df['metabolic_syndrome_harmonized'] == 0)).sum()},"
          f" label missing: {count.isna().sum()}")
    return df


def load_continuous_fasting():
    """Read raw CDC fasting glucose / triglyceride files and their fasting weights."""
    parts = []
    for cyc, (gf, tf) in FASTING_FILES.items():
        g = pd.read_sas(os.path.join(RAW_DIR, gf + ".xpt"), format="xport")
        t = pd.read_sas(os.path.join(RAW_DIR, tf + ".xpt"), format="xport")
        g = g[["SEQN", "LBXGLU"] + [c for c in ("WTSAF2YR", "WTSAF4YR") if c in g]]
        t = t[["SEQN", "LBXTR"] + [c for c in ("WTSAF2YR", "WTSAF4YR") if c in t]]
        raw = g.merge(t, on="SEQN", how="outer", suffixes=("", "_tg"))
        for c in ("WTSAF2YR", "WTSAF4YR"):
            if c + "_tg" in raw:
                raw[c] = raw[c].fillna(raw[c + "_tg"])
        raw = raw.rename(columns={"LBXGLU": "RAW_LBXGLU", "LBXTR": "RAW_LBXTR",
                                  "WTSAF2YR": "RAW_WTSAF2YR", "WTSAF4YR": "RAW_WTSAF4YR"})
        raw["SEQN_new"] = "C-" + raw["SEQN"].astype(int).astype(str)
        parts.append(raw[[c for c in ("SEQN_new", "RAW_LBXGLU", "RAW_LBXTR",
                                       "RAW_WTSAF2YR", "RAW_WTSAF4YR") if c in raw]])
    return pd.concat(parts, ignore_index=True)


def validate_continuous(merged):
    """Harmonized LBXGLU / LBXTR must equal the raw CDC values in 1999-2018."""
    m = merged[merged["SDDSRVYR_x"] > 0]
    for v in ("LBXGLU", "LBXTR"):
        ok = ((m[v] - m["RAW_" + v]).abs() < 0.01)[m["RAW_" + v].notna()]
        print(f"  match {v} 1999-2018 vs CDC   : {ok.mean():.4f}  (n={len(ok)}, of {len(m)})")
        assert len(ok) == len(m) and ok.mean() > 0.999, f"continuous validation failed on {v}"
    # 2001-2002 primary biochemistry exam
    l40 = pd.read_sas(os.path.join(RAW_DIR, "L40_B.xpt"), format="xport")[["SEQN", "LBXSCH"]]
    l40["SEQN_new"] = "C-" + l40["SEQN"].astype(int).astype(str)
    x = m[m["SDDSRVYR_x"] == 2].merge(l40[["SEQN_new", "LBXSCH"]], on="SEQN_new", suffixes=("", "_raw"))
    x = x[x["LBXSCH_raw"].notna()]
    ok = ((x["LBXSCH1"] - x["LBXSCH_raw"]).abs() < 0.01)
    print(f"  match LBXSCH1 2001-2002 vs L40_B : {ok.mean():.4f}  (n={len(ok)})")
    assert ok.mean() > 0.999, "LBXSCH1 does not match L40_B"


def validate(merged):
    """Check that the merge matches the right people: sex, age and lab values must agree."""
    m = merged[merged["SEQN_new"].str.startswith("I-")]
    n = len(m)
    n_w = m["WTPFEX6"].notna().sum()
    print(f"NHANES III rows: {n} | with WTPFEX6: {n_w} | WTPFEX6 > 0: {(m['WTPFEX6'] > 0).sum()}")
    # LBXGLU1 / LBXTR1 are the raw NHANES III values carried by the harmonized file and
    # must match G1P / TGP exactly. LBXGLU / LBXTR are row means over several sources
    # (e.g. LBXGLU averages G1P with the 2-h OGTT glucose G2P) and are reported only for
    # information.
    checks = {
        "sex": (m["RIAGENDR"] == m["HSSEX"]),
        "age (+/-1 y)": ((m["RIDAGEYR"] - m["HSAGEIR"]).abs() <= 1),
        "glucose LBXGLU1 vs G1P": ((m["LBXGLU1"] - m["G1P"]).abs() <= 0.05)[m["G1P"].notna()],
        "TG LBXTR1 vs TGP": ((m["LBXTR1"] - m["TGP"]).abs() <= 0.05)[m["TGP"].notna() & m["LBXTR1"].notna()],
    }
    for name, ok in checks.items():
        print(f"  match {name:24s}: {ok.mean():.4f}  (n={len(ok)})")
        assert ok.mean() > 0.999, f"NHANES III merge validation failed on {name}"
    info = {
        "LBXTR vs TGP": m[["LBXTR", "TGP"]].dropna(),
        "LBXGLU vs G1P": m[["LBXGLU", "G1P"]].dropna(),
    }
    for name, d in info.items():
        exact = ((d.iloc[:, 0] - d.iloc[:, 1]).abs() <= 1).mean()
        print(f"  info  {name:24s}: within 1 mg/dL {exact:.3f}, corr {d.corr().iloc[0, 1]:.3f} (n={len(d)})")
    return checks


def main():
    df = pd.read_csv(INPUT, index_col=0, low_memory=False)
    nh3 = load_nhanes3()

    keep = ["SEQN_new", "HSSEX", "HSAGEIR", "SDPPSU6", "SDPSTRA6", "WTPFEX6", "WTPFSD6", "TGP", "G1P"]
    merged = df.merge(nh3[keep], on="SEQN_new", how="left", validate="one_to_one")
    assert len(merged) == len(df) and (merged["SEQN_new"].values == df["SEQN_new"].values).all()
    merged.index = df.index
    validate(merged)

    cont = load_continuous_fasting()
    merged = merged.merge(cont, on="SEQN_new", how="left", validate="one_to_one")
    merged.index = df.index
    validate_continuous(merged)

    print("Replacing averaged NHANES III values with primary-exam values:")
    merged = fix_nhanes3_values(merged)

    cycle = merged["SDDSRVYR_x"]
    is_nh3 = cycle == -1
    is_9902 = cycle.isin([1, 2])
    is_0318 = cycle >= 3

    w = pd.Series(np.nan, index=merged.index)
    w[is_nh3] = merged.loc[is_nh3, "WTPFEX6"] * YEARS_NH3 / YEARS_TOTAL
    w[is_9902] = merged.loc[is_9902, "WTMEC4YR"] * 4 / YEARS_TOTAL
    w[is_0318] = merged.loc[is_0318, "WTMEC2YR"] * 2 / YEARS_TOTAL
    w[w <= 0] = np.nan
    # Analytic sample = complete cases (fasting labs). In 1999-2018 fasting labs exist only
    # for the morning subsample (~1/2 of MEC), so raw MEC weights under-represent those
    # cycles relative to NHANES III. Rescale each survey cycle so its total equals its
    # share of calendar years, keeping the relative weights within each cycle.
    years = np.where(is_nh3, YEARS_NH3, 2)  # each continuous cycle covers 2 years
    total = w.sum()
    cycle_sum = w.groupby(cycle).transform("sum")
    merged["WT_MEC_COMB"] = w / cycle_sum * total * years / YEARS_TOTAL

    # Fasting-subsample weight (preferred: the outcome needs fasting glucose and TG).
    # NHANES III: morning-session subsample weight WTPFSD6 (0 for afternoon/evening
    # examinees, who were not fasting), 1999-2002: WTSAF4YR, 2003-2018: WTSAF2YR.
    wf = pd.Series(np.nan, index=merged.index)
    wf[is_nh3] = merged.loc[is_nh3, "WTPFSD6"] * YEARS_NH3 / YEARS_TOTAL
    wf[is_9902] = merged.loc[is_9902, "RAW_WTSAF4YR"] * 4 / YEARS_TOTAL
    wf[is_0318] = merged.loc[is_0318, "RAW_WTSAF2YR"] * 2 / YEARS_TOTAL
    wf[wf <= 0] = np.nan
    merged["WT_FAST_COMB"] = wf

    merged["STRATA_COMB"] = np.where(is_nh3, 1000 + merged["SDPSTRA6"], merged["SDMVSTRA"])
    merged["PSU_COMB"] = np.where(is_nh3, merged["SDPPSU6"], merged["SDMVPSU"])

    merged = merged.drop(columns=["HSSEX", "HSAGEIR", "SDPPSU6", "SDPSTRA6", "TGP", "G1P",
                                  "RAW_LBXGLU", "RAW_LBXTR", "RAW_WTSAF2YR", "RAW_WTSAF4YR"])
    merged = merged.set_index("SEQN_new")
    assert merged.index.is_unique
    merged.to_csv(OUTPUT)

    # Summary
    print(f"\nSaved {OUTPUT}")
    print(f"Rows with WT_MEC_COMB: {merged['WT_MEC_COMB'].notna().sum()} / {len(merged)}")
    summary = merged.groupby("SDDSRVYR_x").agg(
        n=("WT_MEC_COMB", "size"),
        n_mec=("WT_MEC_COMB", "count"),
        mec_millions=("WT_MEC_COMB", lambda s: s.sum() / 1e6),
        n_fast=("WT_FAST_COMB", "count"),
        fast_millions=("WT_FAST_COMB", lambda s: s.sum() / 1e6),
    )
    print(summary.round(1).to_string())
    for wcol in ("WT_MEC_COMB", "WT_FAST_COMB"):
        ok = merged[wcol].notna()
        ok &= merged["metabolic_syndrome"].notna()
        y = merged.loc[ok, "metabolic_syndrome"]
        print(f"{wcol}: n={ok.sum()} | MetS unweighted {y.mean():.3f} | weighted "
              f"{np.average(y, weights=merged.loc[ok, wcol]):.3f}")


if __name__ == "__main__":
    main()
