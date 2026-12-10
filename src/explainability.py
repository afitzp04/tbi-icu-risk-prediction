"""
Explainability: which features drive the model predictions using SHAP

Inputs: data/processed/train.pkl                                   src/preprocessing.py
        data/models/<model>_<feature_set>_<search_type>.joblib     src/models.py

Outputs:
        results/shap_lr_importance.csv       mean |SHAP|, coefficient and odds ratio per feature
        results/shap_comparison.csv          feature ranking: logistic regression vs XGBoost
        results/explanatory_odds_ratios.csv  adjusted odds ratios with 95% CIs (explanatory model)
        results/fig_shap_lr_summary.png      SHAP summary (beeswarm) plot, logistic regression
        results/fig_shap_lr_bar.png          mean |SHAP| bar chart, logistic regression
        results/fig_odds_ratios.png          forest plot of adjusted odds ratios

Design notes:
- SHAP (SHapley Additive exPlanations) splits each prediction into contribution
  from every feature. SHAP values are on the log-odds scale, where positive values push predicted
  ICU risk up, and negative values push it down
- Explanations computed on training set and testing set stays untouched
- Logistic regression (the primary model): with linear model, SHAP value of
  feature j for patient is exactly  coefficient_j x (patient's value_j - average value_j), and is
  computed on the preprocessed features.
  This is computed directly and checked against shap.LinearExplainer
"""


# Imports

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# Settings

search_type = "random"     # which tuned model to load that matches models.py
top_n = 15                 # features shown in the figures
max_points = 2000          # patients drawn in summary plot

root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
model_dir = root / "data" / "models"
results_dir = root / "results"


# Readable feature names for figures/tables/report etc

feature_labels = {
    "age": "Age", "temperature": "Temperature", "heartrate": "Heart rate", "resprate": "Respiratory rate",
    "o2sat": "O2 saturation", "sbp": "Systolic BP", "dbp": "Diastolic BP", "pain_score": "Pain score",
    "male": "Male", "triage_bypassed": "Triage bypassed", "pain_unable": "Pain unable to be assessed",
    "esi_1": "ESI 1", "esi_2": "ESI 2", "esi_3plus": "ESI 3 to 5", "esi_missing": "ESI missing",
    "arrival_ambulance": "Arrival: ambulance", "arrival_helicopter": "Arrival: helicopter",
    "arrival_walk_in": "Arrival: walk-in", "arrival_unknown": "Arrival: unknown",
    "cc_ich": "Complaint: ICH / head bleed", "cc_sdh_sah": "Complaint: SDH / SAH",
    "cc_transfer": "Complaint: transfer", "cc_impact": "Complaint: high-energy impact",
    "cc_altered_mental": "Complaint: altered mental status",
    "cc_fall": "Complaint: fall", "shock_index": "Shock index",
}

accent = "#4d8cd9"

# Feature labelling function
def label(name):
    return feature_labels.get(name, name)


# SHAP values

# Transformed features function
def transformed(pipe, X):
    """Features after pipeline's preprocessing i.e., median imputation + scaling
    """

    # from preprocessor step in pipeline
    # transforms X to preprocessed features used by model
    prep = pipe.named_steps["prep"]
    Xt = prep.transform(X)
    return pd.DataFrame(np.asarray(Xt, dtype = float), columns = prep.get_feature_names_out(), index = X.index)

# Linear SHAP value function
def linear_shap(pipe, X):
    """Exact SHAP values for the logistic regression pipeline (log-odds scale)
    """

    # SHAP value = coefficient x (patient's value - average value) on preprocessed feature
    Xt = transformed(pipe, X)
    coef = pipe.named_steps["model"].coef_.ravel()
    shap_values = (Xt - Xt.mean()) * coef
    return shap_values, Xt, pd.Series(coef, index = Xt.columns)

# Ensure SHAP values sum to log-odds prediction from model
def check_against_library(pipe, Xt, shap_values):
    """If shap is installed, confirm the hand-computed values match shap.LinearExplainer
    """

    # skip check if shap not installed
    try:
        import shap
    except ImportError:
        print("  (shap not installed: skipping the library cross-check)")
        return
    # use shap.LinearExplainer and compare to computed values
    explainer = shap.LinearExplainer(pipe.named_steps["model"],
                                     shap.maskers.Independent(Xt.values, max_samples=len(Xt)))
    lib = np.asarray(explainer.shap_values(Xt.values))
    gap = float(np.max(np.abs(lib - shap_values.values)))
    print(f"  cross-check with shap.LinearExplainer: max difference {gap:.2e}")

# Tree models SHAP values function
def tree_shap(pipe, X):
    """SHAP values for a tree model (XGBoost) via shap.TreeExplainer
    """

    # returns one SHAP value per feature per patient
    # on log-odds scale
    import shap
    Xt = transformed(pipe, X)
    values = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)
    values = values[1] if isinstance(values, list) else values      # some shap versions return one array per class: keep ICU (positive) class
    return pd.DataFrame(np.asarray(values), columns = Xt.columns, index = Xt.index)


# Explanatory model: adjusted odds ratios with reference categories

# for categorical features, reference becomes most common category in that group
reference = ["esi_2", "arrival_ambulance"]


# continuous features reported via clinically meaningful unit
units = {"age": (10, "per 10 years"), "temperature": (1, "per 1 °F"), "heartrate": (10, "per 10 bpm"),
         "resprate": (1, "per 1 breath/min"), "o2sat": (1, "per 1%"), "sbp": (10, "per 10 mmHg"),
         "dbp": (10, "per 10 mmHg"), "pain_score": (1, "per 1 point"), "shock_index": (0.1, "per 0.1")}


# Odds ratios function
def explanatory_odds_ratios(X, y):
    """Unpenalised logistic regression with reference categories -> returns odds ratios with 95% CIs
    Missing continuous values are filled with training median (triage_bypassed flag carries
    information that they were missing).
    Columns do not vary and reference categories are dropped
    """

    from sklearn.linear_model import LogisticRegression
    from scipy.stats import norm

    # Z = X without reference categories
    # continuous features are median-filled and expressed per clinical unit
    Z = X.drop(columns = [c for c in reference if c in X.columns]).copy()
    for col, (step, _) in units.items():
        if col in Z:
            Z[col] = Z[col].fillna(Z[col].median()) / step
    Z = Z.loc[:, Z.nunique() > 1].astype(float)

    # fit logistic regression to get coefficients and standard errors
    model = LogisticRegression(penalty = None, max_iter = 10000).fit(Z, y)
    
    # standard errors from covariance matrix of coefficients
    D = np.column_stack([np.ones(len(Z)), Z.values]) # D -> design matrix with intercept
    p = model.predict_proba(Z)[:, 1] # p -> predicted probability of ICU admission
    cov = np.linalg.pinv(D.T @ (D * (p * (1 - p))[:, None])) # cov -> covariance matrix of coefficients
    se = np.sqrt(np.diag(cov))[1:] # se -> standard errors of coefficients (excludes intercept)
    beta = model.coef_.ravel() # beta -> coefficients of features (excludes intercept)
    
    # create table
    out = pd.DataFrame({
        "feature": [label(c) for c in Z.columns],
        "per": [units[c][1] if c in units else "yes vs no" for c in Z.columns],
        "odds_ratio": np.exp(beta),
        "ci_low": np.exp(beta - 1.96 * se),
        "ci_high": np.exp(beta + 1.96 * se),
        "p_value": 2 * norm.sf(np.abs(beta / se)),
    }, index = Z.columns)
    
    # flag unstable estimates (wide CIs)
    # e.g., separation -> category where almost everyone has same outcome
    unstable = (out["ci_high"] > 1e3) | (out["ci_low"] < 1e-3)
    out["note"] = np.where(unstable, "unstable estimate (separation or very few patients)", "")
    return out.sort_values("odds_ratio", ascending = False)


# Figure for adjusted odds ratios function
def plot_odds_ratios(table, path):
    """Forest plot of adjusted odds ratios (log scale) and reference line at 1
    """

    # unstable estimates not drawn as they stretch plot axes
    t = table[table["note"] == ""].iloc[::-1]      
    sig = (t["ci_low"] > 1) | (t["ci_high"] < 1)   # CI does not cross 1 -> significant
    fig, ax = plt.subplots(figsize = (7.5, 0.3 * len(t) + 1.3))
    ys = np.arange(len(t))

    ax.hlines(ys, t["ci_low"], t["ci_high"], color = np.where(sig, accent, "#b5b4ad"), lw = 1.8)
    ax.scatter(t["odds_ratio"], ys, color = np.where(sig, accent, "#b5b4ad"), s = 22, zorder = 3)
    ax.axvline(1, color = "#8a8984", lw = 0.9, ls = "--")
    ax.set_xscale("log")
    
    lo, hi = t["ci_low"].min(), t["ci_high"].max() # range
    # rounded ticks on log scale
    ticks = [v for v in [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16] if lo / 1.5 <= v <= hi * 1.5]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(ys, [f"{f} ({p})" for f, p in zip(t["feature"], t["per"])], fontsize = 8.0)
    ax.set_xlabel("Adjusted odds ratio of ICU admission (95% CI, log scale)\n  <- lower risk | higher risk ->")
    ax.set_title("Adjusted odds ratios (reference: ESI 2, ambulance arrival)", loc = "left", fontsize = 11)
    ax.spines[["top", "right", "left"]].set_visible(False)

    ax.grid(axis = "x", alpha = 0.25, linewidth = 0.6)
    ax.set_axisbelow(True)
    
    fig.tight_layout()
    fig.savefig(path, dpi = 300)
    
    plt.close(fig)


# Figures

# Bar chart function
def plot_bar(importance, path, title = "Most influential features, logistic regression (training set)"):
    """Bar chart of mean |SHAP| values for top features
    """

    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize = (6.5, 0.3 * len(top) + 1.4))
    ax.barh([label(f) for f in top.index], top.values, color = accent, height = 0.55)

    # value labels
    for i, v in enumerate(top.values):
        ax.text(v + top.values.max() * 0.01, i, f"{v:.2f}", va = "center", fontsize = 7.5, color = "#6b6b66")

    # minimal axes
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis = "y", length = 0, labelsize = 9)
    ax.tick_params(axis = "x", labelsize = 8.5)
    ax.grid(axis = "x", alpha = 0.25, linewidth = 0.6)
    ax.set_xlabel("Mean |SHAP value| (log-odds of ICU admission)", fontsize = 9)

    ax.set_axisbelow(True)

    # centre title
    fig.suptitle(title, fontsize = 11, x = 0.5) 
    fig.tight_layout()
    fig.savefig(path, dpi = 300)
    
    plt.close(fig)


# Summarise

# Summary plot function
def plot_summary(shap_values, X_raw, importance, path, seed = 42, title = "How each feature shifts predicted ICU risk, logistic regression"):
    """Beeswarm-style summary: one dot per patient per feature.
    Position = SHAP value, colour = the patient's feature value (light = low, dark = high)
    """

    # plot at most max_points patients (all 1,960 training stays fit) and seed keeps it reproducible
    feats = list(importance.head(top_n).index)[::-1]
    rng = np.random.default_rng(seed) # reproducibility
    rows = rng.choice(len(shap_values), size = min(max_points, len(shap_values)), replace = False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#d6e6f9", "#3c82d8", "#17365f"])

    fig, ax = plt.subplots(figsize = (7.5, 0.36 * len(feats) + 1.6))
    # small vertical "jittering" prevents dots overlapping
    # colour becomes percentile rank of feature value
    for i, f in enumerate(feats):
        s = shap_values[f].values[rows]
        raw = X_raw[f].values[rows].astype(float) if f in X_raw else np.full(len(rows), np.nan)
        # more robust colour for outliers
        # missing raw values in grey
        known = ~np.isnan(raw)
        colour_val = np.full(len(raw), np.nan)
        if known.sum() > 1:
            if set(np.unique(raw[known])) <= {0, 1}:
                colour_val[known] = raw[known] # binary where lightest is no, darkest is yes
            else:
                colour_val[known] = pd.Series(raw[known]).rank(pct = True).values # continuous for percentile rank

        jitter = rng.normal(0, 0.08, len(s))
        ax.scatter(s[~known], i + jitter[~known], s = 6, color = "#c3c2b7", alpha = 0.7, linewidths = 0, zorder = 3)
        ax.scatter(s[known], i + jitter[known], s = 6, c = colour_val[known], cmap = cmap, vmin = 0, vmax = 1,
                   alpha = 0.8, linewidths = 0)

    ax.axvline(0, color = "#8a8984", lw =  0.8)
    ax.set_yticks(range(len(feats)), [label(f) for f in feats], fontsize = 9)
    
    ax.set_xlabel("SHAP value (impact on log-odds of ICU admission)\n  <- lowers risk | raises risk ->")
    
    ax.spines[["top", "right", "left"]].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap = cmap, norm = plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax = ax, fraction = 0.03, pad = 0.02, ticks = [0, 1])
    cbar.ax.set_yticklabels(["Low", "High"], fontsize = 8)
    cbar.set_label("Feature value (grey = missing, imputed)", fontsize = 8)

    fig.suptitle(title, fontsize = 11, x = 0.5) 
    fig.tight_layout()
    fig.savefig(path, dpi = 300)

    plt.close(fig)


# Run

def main():
    # hide library warnings for readable output
    warnings.filterwarnings("ignore")
    train = pd.read_pickle(processed / "train.pkl")
    
    # SHAP values for logistic regression and XGBoost
    X = train["X"]
    fs = train.get("feature_set", "A")
    results_dir.mkdir(parents = True, exist_ok = True) # create if non existing

    # logistic regression (primary model): exact linear SHAP
    lr = joblib.load(model_dir / f"logistic_regression_{fs}_{search_type}.joblib")
    print(f"Logistic regression, feature set {fs}: {len(X)} training stays")
    lr_shap, Xt, coef = linear_shap(lr, X)
    check_against_library(lr, Xt, lr_shap)

    # check patient's log-odds = same baseline + sum of their SHAP values
    baseline = lr.decision_function(X) - lr_shap.sum(axis = 1).values
    print(f"  additivity check (spread of baseline, should be ~0): {baseline.std():.2e}")

    # sort mean |SHAP| values to get most influential
    importance = lr_shap.abs().mean().sort_values(ascending = False)
    binary = {f for f in X.columns if set(X[f].dropna().unique()) <= {0, 1}}

    # grouped importance: one-hot categories of the same variable summed per patient (exact for linear SHAP)
    group_cols = {"ESI (all levels)": [c for c in lr_shap.columns if c.startswith("esi_")],
                  "Arrival mode (all categories)": [c for c in lr_shap.columns if c.startswith("arrival_")]}
    grouped = lr_shap.copy()
    for g, cols in group_cols.items():
        grouped[g] = lr_shap[cols].sum(axis = 1)
        grouped = grouped.drop(columns = cols)
    importance_grouped = grouped.abs().mean().sort_values(ascending = False)
    importance_grouped.round(4).to_csv(results_dir / "shap_lr_importance_grouped.csv")
    plot_bar(importance_grouped, results_dir / "fig_shap_lr_bar_grouped.png",
             title = "Most influential variables, categories combined\n (logistic regression, training set)")

    # 0/1 columns -> odds ratio is yes vs no
    # continuous columns are standardised so per 1 SD
    table = pd.DataFrame({
        "feature": [label(f) for f in importance.index],
        "mean_abs_shap": importance.values,
        "coefficient": coef[importance.index].values,
        "odds_ratio": np.exp(coef[importance.index].values),
        "odds_ratio_per": ["yes vs no" if f in binary else "1 SD" for f in importance.index],
    })

    # save results and figures
    table.round(4).to_csv(results_dir / "shap_lr_importance.csv", index = False)
    plot_bar(importance, results_dir / "fig_shap_lr_bar.png",
             title = "Most influential features, categories shown separately\n (logistic regression, training set)")
    plot_summary(lr_shap, X, importance, results_dir / "fig_shap_lr_summary.png")

    # print top features
    pd.set_option("display.width", 200)
    print(f"\nTop {top_n} features, logistic regression (training set):")
    print(table.head(top_n).round(3).to_string(index = False))


    # save adjusted odds ratios
    ors = explanatory_odds_ratios(X, train["y"].values)
    ors.round(4).to_csv(results_dir / "explanatory_odds_ratios.csv", index = False)
    plot_odds_ratios(ors, results_dir / "fig_odds_ratios.png")
    print("\nAdjusted odds ratios (reference: ESI 2, ambulance arrival, training set):")
    print(ors.round(3).to_string(index = False))


    # XGBoost SHAP values
    xgb_path = model_dir / f"xgboost_{fs}_{search_type}.joblib"
    try:
        xgb_shap = tree_shap(joblib.load(xgb_path), X)
        xgb_importance = xgb_shap.abs().mean()

        # group comparison
        xgb_grouped = xgb_shap.copy()
        for g, cols in group_cols.items():
            xgb_grouped[g] = xgb_shap[cols].sum(axis = 1)
            xgb_grouped = xgb_grouped.drop(columns = cols)

        xgb_importance_grouped = xgb_grouped.abs().mean()
        both_g = pd.DataFrame({"lr": importance_grouped, "xgb": xgb_importance_grouped})
        rho_g = spearmanr(both_g["lr"], both_g["xgb"]).correlation
        top = both_g["lr"].sort_values(ascending = False).head(6).index
        rho_top = spearmanr(both_g.loc[top, "lr"], both_g.loc[top, "xgb"]).correlation
        print(f"\nGrouped variables: Spearman rho = {rho_g:.2f} (all), {rho_top:.2f} (top 6 by LR)")
        both_g.round(4).to_csv(results_dir / "shap_comparison_grouped.csv")        

        # both -> compares feature ranking of both LR and XGBoost
        both = pd.DataFrame({"lr_mean_abs_shap": importance, "xgb_mean_abs_shap": xgb_importance})
        both["lr_rank"] = both["lr_mean_abs_shap"].rank(ascending = False).astype(int)
        both["xgb_rank"] = both["xgb_mean_abs_shap"].rank(ascending = False).astype(int)
        both = both.sort_values("lr_rank")
        both.index = [label(f) for f in both.index]
        both.round(4).to_csv(results_dir / "shap_comparison.csv")
        rho = spearmanr(both["lr_rank"], both["xgb_rank"]).correlation

        print(f"\nFeature ranking, logistic regression vs XGBoost (Spearman rho = {rho:.2f}):")
        print(both.head(top_n)[["lr_rank", "xgb_rank"]].to_string())

    # skips comparison if shap or xgboost are unavailable or file is missing
    except Exception as err:
        print(f"\n(XGBoost comparison skipped: {err.__class__.__name__}: {err}. Try: pip install shap)")

    print("\nSaved results/shap_*.csv, results/explanatory_odds_ratios.csv and results/fig_*.png")

if __name__ == "__main__":
    main()