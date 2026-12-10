"""
Pre-processing: prepare cohort for model training

Inputs:  data/interim/cohort.pkl     saved at end of notebooks/exploration.ipynb
Outputs: data/processed/train.pkl    features, outcome, patients IDs for training set
         data/processed/test.pkl     same as above for test set

Design notes:
- only information available at ED triage is used as feature
- steps that learn from data (e.g., filling missing values or scaling) not applied here
- they are defined in make_preprocessor() and fitted later on training data only to prevent leakage
- train/test split is by patient so no patient appears in both sets and repeat visits cannot leak
"""


# Imports

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Settings

# script and root locations
root = Path(__file__).resolve().parents[1] # project root folder
cohort_path = root / "data" / "interim" / "cohort.pkl"
out_dir = root / "data" / "processed"

# target column predicted by model where 1 = ICU admission within window, 0 = no ICU admission within window
outcome = "icu_24h"


# Feature sets

# A = baseline triage variables (vitals, age, sex, pain, ESI, arrival mode, flags)
# B = A + chief complaint flags
# C = B + derived vital sign features
feature_set = "B"

# Ablation i.e., removing information to measure its contribution to model performance
# drop_esi = True -> removes ESI acuity columns
# how well does model perform without ESI i.e., beyond nurse's score at triage
drop_esi = False

# chief complaint flags = 1 when free-text complaint matches pattern below, otherwise = 0
# patterns:
    # \b = word boundary e.g., "ich" for "intracerebral hemorrhage" will not match "which"
    # | = "or" -> matches listed terms
    # partial word matches longer words that contain it e.g., confus means confused, confusion

chief_complaint_flags = {
    "cc_ich":            r"\bich\b|head bleed|intracerebral|intraparenchymal",                      # brain tissue bleed
    "cc_sdh_sah":        r"\bsdh\b|\bsah\b|subdural|subarachnoid",                                  # bleed around brain
    "cc_transfer":       r"transfer",                                                               # from another hospital
    "cc_impact":         r"\bmvc\b|\bmva\b|ped struck|pedestrian|\bmca\b|motorcycle|bicycl|\bbike", # high energy accident e.g., road crash
    "cc_altered_mental": r"altered mental|\bams\b|unresponsive|seizure|confus|letharg",             # reduced consciousness or seizure
    "cc_fall":           r"fall",                                                                   # fall mechanism e.g., slip
}

# fixed seed for reproducibility
random_state = 42

# continuous features: missing values filled with training median
# then standardised later by make_preprocessor()
numeric = ["age", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_score"]

# columns describe what occurs after triage -> NEVER used as features
leakage = ["hadm_id", "outtime", "disposition", "icu_intime", "hours_to_icu",
           "icu_any", "icu_24h", "first_vitals_mins"]


# Features

# Feature building function

def build_features(cohort: pd.DataFrame) -> pd.DataFrame:
    """Create feature matrix X from triage variables
    Encoding categories as 0/1 does not learn from data,
    so can be completed before train/test split
    """

    # match cohort row order
    X = pd.DataFrame(index = cohort.index)

    # continuous features (still with missing values)
    X[numeric] = cohort[numeric]

    # binary flags
    # M or F for gender where male = 1, female = 0, missing -> stops script
    assert cohort["gender"].isin(["M", "F"]).all(), "missing or unexpected gender values"
    X["male"] = (cohort["gender"] == "M").astype(int)
    X["triage_bypassed"] = cohort["triage_bypassed"].astype(int)   # whole triage form is blank
    X["pain_unable"] = cohort["pain_unable"].astype(int)           # pain could not be assessed -> proxy for consciousness
    
    # where ESI acuity is categorised as ESI (1, 2, 3plus)
    # missing acuity is kept as own category as it is assumed to be informative
    # ESI 4 and 5 combined with 3 to form 3plus due to rarity of ESI 4 and 5
    esi = cohort["acuity"].map({1: "1", 2: "2", 3: "3plus", 4: "3plus", 5: "3plus"}).fillna("missing")
    # get_dummies -> turn categories into their own 0/1 columns
    X = X.join(pd.get_dummies(esi, prefix = "esi", dtype = int))
    
    # categorise arrival mode e.g., ambulance, helicopter, walk in
    # missing treated as "unknown"
    arrival = (cohort["arrival_transport"].fillna("UNKNOWN")
                .str.lower().str.replace(" ", "_"))
    X = X.join(pd.get_dummies(arrival, prefix="arrival", dtype = int))


    # Feature set definitions

    # Feature set B -> chief complaints

    if feature_set in ("B", "C"):
        complaint = cohort["chiefcomplaint"].fillna("").str.lower()
        for name, pattern in chief_complaint_flags.items():
            X[name] = complaint.str.contains(pattern, regex = True).astype(int)

    # Feature set C -> derived vital sign features

    # standard clinical thresholds chosen for vitals
    # missing vital gives zero in Yes/No flag
    # but fully missing vitals are already accounted for by "triage_bypassed"
    # shock_index remains missing when either value is missing
    # but later filled with training median like other continuous columns
    if feature_set == "C":
        X["shock_index"] = cohort["heartrate"] / cohort["sbp"]          # > 0.9 suggests shock
        X["hypoxia"] = (cohort["o2sat"] < 94).astype(int)               # low oxygen saturation
        X["hypotension"] = (cohort["sbp"] < 90).astype(int)             # low blood pressure
        X["hypertension"] = (cohort["sbp"] > 160).astype(int)           # raised BP (possible Cushing response where BP rises to keep blood flowing to brain)
        X["tachycardia"] = (cohort["heartrate"] > 100).astype(int)      # fast heart rate
        X["age_65plus"] = (cohort["age"] >= 65).astype(int)             # older patients at higher risk
    
    return X


# Train/test split by patient

# Split function

def split_by_patient(X, y, groups, test_folds=3, n_folds=10):
    """Return True/False mask marking test set (about 30% of stays)
    StratifiedGroupKFold divides patients into 10 folds
    but keeps ICU rate similar in each fold - 3 folds become the test set
    All stays of a patient fall in same fold, so no patient is in both sets
    """

    sgkf = StratifiedGroupKFold(n_splits = n_folds, shuffle = True, random_state = random_state)
    fold = np.zeros(len(y), dtype = int)
    k = 0
    for train_idx, test_idx in sgkf.split(X, y, groups):
        fold[test_idx] = k # record which of 10 folds each stay is in
        k = k + 1
    return fold < test_folds


# Continuous columns for pre-processor

# Continuous columns function

def numeric_columns(X):
    """Return continuous columns present in X
    shock_index will only exist for feature set C. Columns chosen
    from X so that the pre-processor always matches feature set
    saved, regardless of what feature_set is set to in script
    """

    cols = []
    for c in numeric + ["shock_index"]:
        if c in X.columns:
            cols.append(c)
    return cols

# Pre-processor function
def make_preprocessor() -> ColumnTransformer:
    """Fill missing numeric values with training median and standardise
    Standardising rescales column to mean 0 and standard deviation 1,
    so features measured in varying units can be compared

    Binary and category columns pass through unchanged
    Used inside model pipelines in models.py, so it is re-fitted within
    every cross-validation fold but never sees data it is evaluated on
    """

    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy = "median")),
        ("scale", StandardScaler()),
    ])

    # numeric_columns passed as function (not list)
    # so continuous columns in X are picked up when it is fitted
    return ColumnTransformer(
        [("numeric", numeric_steps, numeric_columns)],
        remainder = "passthrough",              # keep flags and categories as is
        verbose_feature_names_out = False,      # keep names without "numeric__" prefix
    )

# Run

def main():
    # reset_index gives clean row numbers 0, 1, 2...
    # eval.py matches row numbers back to cohort
    cohort = pd.read_pickle(cohort_path).reset_index(drop=True)
    assert cohort["stay_id"].is_unique, "duplicate ED stays in cohort"

    # fs_tag records which feature set is used to save separately
    X = build_features(cohort)
    fs_tag = feature_set
    if drop_esi:
        esi_cols = []
        for c in X.columns:
            if c.startswith("esi_"):
                esi_cols.append(c)
        X = X.drop(columns = esi_cols)
        fs_tag = feature_set + "_noesi"
    y = cohort[outcome].astype(int)
    groups = cohort["subject_id"]
 
    # check -> stop when post-triage information found in features
    leaked = []
    for c in leakage:
        if c in X.columns:
            leaked.append(c)
    assert len(leaked) == 0, "Leakage columns in features: " + str(leaked)

    # save as dictionaries with features, outcomes, IDs, tags
    is_test = split_by_patient(X, y, groups)
    train = {"X": X[~is_test], "y": y[~is_test], "groups": groups[~is_test], "feature_set": fs_tag}
    test = {"X": X[is_test], "y": y[is_test], "groups": groups[is_test], "feature_set": fs_tag}
    
    # check -> no patient in both sets
    overlap = set(train["groups"]) & set(test["groups"])
    assert not overlap, f"{len(overlap)} patients appear in both sets"

    # save both sets
    # create folder if non existing yet
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(train, out_dir / "train.pkl")
    pd.to_pickle(test, out_dir / "test.pkl")

    # summary with feature list, size, ICU rate, bypassed triage rate
    print("Features (" + str(X.shape[1]) + "):", list(X.columns))
    print()
    for name, part in [("train", train), ("test", test)]:
        print(name, ":", len(part["y"]), "stays,", part["groups"].nunique(), "patients,",
              "ICU rate", round(part["y"].mean() * 100, 1), "%,",
              "bypassed", round(part["X"]["triage_bypassed"].mean() * 100, 1), "%")
    print("\nPatients in both sets:", len(overlap))
    print("Saved to", out_dir)

    # in secondary feature sets -> number of training stays for each flag and ICU rate
    if feature_set in ("B", "C"):
        Xtr, ytr = train["X"], train["y"]
        flags = list(chief_complaint_flags)

        if feature_set == "C":
            flags += ["hypoxia", "hypotension", "hypertension", "tachycardia", "age_65plus"]
    
        for name in flags:
            on = Xtr[name] == 1
            print(name, ":", on.sum(), "stays, ICU rate", round(ytr[on].mean() * 100, 1), "%")
        print()
 
if __name__ == "__main__":
    main()