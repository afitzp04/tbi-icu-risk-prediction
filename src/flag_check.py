"""How much gain over ESI comes from triage bypass flag

Added after  main analysis.
Prints summary results and saves nothing.

Inputs: data/processed/train.pkl                         created by src/preprocessing.py
Training set only, out-of-fold predictions.
        data/models/logistic_regression_B_random.joblib  created by src/models.py

Run from the project folder: python src/flag_check.py
"""

# imports
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

d = pd.read_pickle("data/processed/train.pkl")
X, y, g = d["X"].reset_index(drop=True), np.asarray(d["y"]), np.asarray(d["groups"])
esi = [c for c in X.columns if c.startswith("esi_")]
assert len(esi) == 4, f"expected 4 ESI columns, found {esi}: train.pkl is not feature set B"

# same grouped folds for tuning etc

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# define oofs
def oof(model, data):
    """Out-of-fold predicted probabilities"""
    return cross_val_predict(clone(model), data, y, groups=g, cv=cv, method="predict_proba")[:, 1]


simple = LogisticRegression(max_iter=2000)
full = joblib.load("data/models/logistic_regression_B_random.joblib")
p = {"ESI": oof(simple, X[esi]),
     "ESI + flag": oof(simple, X[esi + ["triage_bypassed"]]),
     "full model": oof(full, X)}

# 1000 bootstrap resamples again
# same resamples for every comparison

rng = np.random.default_rng(42)
ids = np.unique(g)
rows = {i: np.where(g == i)[0] for i in ids}
boot = [np.concatenate([rows[i] for i in rng.choice(ids, len(ids))]) for _ in range(1000)]

for k, v in p.items():
    print(f"{k:12} AUROC {roc_auc_score(y, v):.3f}")
for a, b in [("ESI + flag", "ESI"), ("full model", "ESI + flag"), ("full model", "ESI")]:
    diff = [roc_auc_score(y[r], p[a][r]) - roc_auc_score(y[r], p[b][r]) for r in boot]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f"{a} minus {b}: {roc_auc_score(y, p[a]) - roc_auc_score(y, p[b]):.3f} ({lo:.3f} to {hi:.3f})")