"""
Evaluation: performance of models compared to ESI baseline

Inputs: data/processed/train.pkl, data/processed/test.pkl       src/preprocessing.py
        data/models/<model>_<feature_set>_<search_type>.joblib  src/models.py
        data/interim/cohort.pkl                                 subgroup variables, ESI

Outputs:
        results/eval_<mode>_metrics.csv                 performance of each model + ESI with 95% CIs
        results/eval_<mode>_comparisons.csv             AUROC differences vs ESI, vs logistic regression
        results/eval_<mode>_subgroups.csv               performance of primary model in patient subgroups
        results/eval_<mode>_thresholds.csv              decision threshold for each model
        results/eval_<mode>_sensitivity.csv             direct arrivals sensitivity analysis
        results/eval_<mode>_decision_curve.csv          net benefit by threshold
        results/eval_<mode>_decision_summary.csv        net benefit of primary model vs best alternative in clinical range
        results/fig_<mode>_decision_curve.png           decision curve with ESI rules
        results/fig_<mode>_roc.png                      ROC curves, all models + ESI
        results/fig_<mode>_calibration.png              calibration curves 
        results/fig_<mode>_calibration_primary.png      calibration of primary model plus risk histogram
        results/fig_<mode>_decision_curve_primary.png   decision curve of primary model vs ESI rules
        results/fig_<mode>_subgroups.png                AUROC gain over ESI by subgroup (primary model)
        data/processed/predictions_<mode>.pkl           patient-level predictions -> not committed
        

... where mode is either "dev" or "final"

Modes:
- "dev" ->    evaluates out-of-fold predictions on training set, used to build and
              check evaluation (leaves test set untouched)
- "final" ->  evaluates held-out test set, run once after models and features are frozen
              and report results

Design notes:
- Decision thresholds chosen on out-of-fold training predictions (never on test set)
- Chooses highest cut off that still catches target_recall of ICU patients i.e., fewest false alarms
- 95% confidence intervals come from bootstrap resampling patients so repeat visits
  stay together. The same resamples are used for every model so differences between
  models will be paired
- Subgroup cells with fewer than min_cell stays are suppressed before saving so saved
  tables can be committed to repository
"""


#  Imports

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve, average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline

from preprocessing import random_state


# Settings

mode = "dev"                       # "dev": out-of-fold training predictions, "final": test set (run once)
search_type = "random"             # which tuned model to load that matches model.py
primary = "logistic_regression"    # simplest of equally best models in CV
target_recall = 0.80               # catch ≥ 80% of ICU patients
n_boot = 1000                      # bootstrap resamples for confidence intervals
min_cell = 10                      # suppress subgroup results based on fewer stays than this
n_folds = 5                        # folds
clinical_range = (0.2, 0.5)        # clinically relevant decision thresholds for curve

# ESI rules
# fixed yes/no -> flagged when flipped ESI score is at or above the cut-off
# bypassed (missing ESI) scores 0 -> always flagged, as seen in esi_score
esi_rules = {"ESI rule: ICU if ESI 1 or bypassed": -1,
             "ESI rule: ICU if ESI 1 or 2 or bypassed": -2}


root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed"
model_dir = root / "data" / "models"
cohort_path = root / "data" / "interim" / "cohort.pkl"
results_dir = root / "results"

model_names = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp"]
labels = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM", "mlp": "MLP", "esi": "ESI alone"}

# fixed colour per model so figures match
# ESI is grey dashed reference line
colours = {"logistic_regression": "#4d8cd9", "random_forest": "#e6794e", "xgboost": "#1ecf91",
           "lightgbm": "#ecbe5a", "mlp": "#a95374", "esi": "#75756f"}



# Load data and models
def load():
    """Load splits, fitted models and cohort (for ESI and subgroups)"""
    
    train = pd.read_pickle(processed / "train.pkl")
    test = pd.read_pickle(processed / "test.pkl")
    fs = train.get("feature_set", "A")

    models = {}
    for name in model_names:
        path = model_dir / f"{name}_{fs}_{search_type}.joblib"
        if path.exists():
            models[name] = joblib.load(path)
        else:
            # skip if not tuned
            print(f"  (no saved model for {name}: {path.name} not found -> skipping)")

    # split keeps cohort row numbers to match back
    cohort = pd.read_pickle(cohort_path).reset_index(drop=True)
    for part in (train, test):
        assert (cohort.loc[part["X"].index, "subject_id"].values == part["groups"].values).all(), \
            "cohort.pkl does not match saved split: rerun preprocessing.py"
        
    return train, test, cohort, models, fs


# Out-of-fold prediction function
def out_of_fold(model, X, y, groups):
    """Predicted risk for each training stay from model that has not seen this patient
    Tuned pipeline is cloned i.e., same hyperparameters, unfitted, and refitted in
    each patient-grouped fold
    """

    cv = StratifiedGroupKFold(n_splits = n_folds, shuffle = True, random_state = random_state)
    return cross_val_predict(clone(model), X, y, groups = groups, cv = cv, method = "predict_proba")[:, 1]


# ESI score function
def esi_score(cohort, index):
    """ESI as a risk score -> lower ESI means more urgent, so scale is flipped.
    Missing acuity (triage bypassed due to urgency) is treated as most urgent level (0)
    """

    return -cohort.loc[index, "acuity"].fillna(0).values


# Threshold function
def threshold_for_recall(y, p, target):
    """Highest threshold whose recall is still >= target i.e., gives fewest false alarms
    """

    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    return float(thr[ok[0]]) if len(ok) else 0.5


# Metric functions

# Classification at threshold function
def classification_metrics(y, p, threshold):
    """Sensitivity, specificity, PPV, NPV and F1 at given threshold
    """

    # patients at or above decided threshold are flagged for ICU admission
    pred = p >= threshold
    tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0)) # flagged -> went to ICU/did not go to ICU
    fn, tn = np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0)) # not flagged -> went to ICU/did not go to ICU
    sens = tp / (tp + fn) if tp + fn else np.nan # sensitivity (recall) -> true positive i.e., share of ICU patients who are flagged
    spec = tn / (tn + fp) if tn + fp else np.nan # specificity -> true negative i.e., share of non-ICU patients who are not flagged
    ppv = tp / (tp + fp) if tp + fp else np.nan # positive predictive value (precision) -> share of flagged patients who went to ICU
    npv = tn / (tn + fn) if tn + fn else np.nan # negative predictive value -> share of non-flagged patients who did not go to ICU
    f1 = 2 * ppv * sens / (ppv + sens) if ppv + sens else np.nan # harmonic mean of precision and recall where 1 is perfect
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "f1": f1,
            "flagged_%": 100 * pred.mean()} # % of patients flagged at this threshold

# Safe AUC function
def safe_auc(y, p):
    """AUROC or NaN if only one class is present
    May occur in small bootstrap sample
    """
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan

# Bootstrap resampling function
def patient_bootstrap(groups, n_boot, seed = random_state):
    """Yield row indices for n_boot resamples of patients
    All stays of patient kept together
    """

    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    patients = np.unique(g)
    rows_of = {pt: np.where(g == pt)[0] for pt in patients}
    for _ in range(n_boot):
        drawn = rng.choice(patients, size = len(patients), replace = True)
        yield np.concatenate([rows_of[pt] for pt in drawn])

# Confidence interval function
def ci(values):
    """95% percentile interval and ignoring NaNs
    """
    v = np.asarray(values, dtype = float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)

# Calibration slope function
def calibration_slope(y, p):
    """Calibration slope:
    1 = well calibrated
    < 1 = predictions too extreme
    > 1 = too cautious
    """
    # regress outcome onto logit(predicted risk) where fitted coefficient becomes slope
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    # C = 1e6 -> almost no regularisation so slope does not shrink towards 0
    return float(LogisticRegression(C = 1e6).fit(logit, y).coef_[0, 0])

# Calibration slope function
def calibration_intercept(y, p):
    """Calibration in the large on the log-odds scale where
    0 = average risk correct
    < 0 = predictions too high on average
    > 0 = predictions too low on average
    """

    # logistic regression of outcome with logit(p) as a fixed offset
    # solved for intercept only
    p = np.clip(p, 1e-6, 1 - 1e-6)
    offset = np.log(p / (1 - p))
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + offset)))
        step = np.sum(y - mu) / np.sum(mu * (1 - mu))
        a += step
        if abs(step) < 1e-8:
            break
    return float(a)

# Figures functions

# Style function
def style(ax):
    # remove top and right spines
    # add grid
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha = 0.25, linewidth = 0.6)

# Plotting ROC curve function
def plot_roc(y, preds, aucs, path, title, point = None):
    fig, ax = plt.subplots(figsize = (6, 5.5))
    ax.plot([0, 1], [0, 1], color = "#b0af9e", lw = 1, ls = ":", label = "Chance (0.50)")

    # plot for each model with AUROC in legend
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        is_esi = name == "esi"
        ax.plot(fpr, tpr, color = colours[name], lw = 1 if is_esi else 1.4, ls = "--" if is_esi else "-",
                label = f"{labels[name]} ({aucs[name]:.3f})")

    # operating point 
    if point is not None:
        ax.scatter(*point, color = colours[primary], s = 45, zorder = 5, edgecolor = "black", linewidth = 0.8,
                   label = f"{labels[primary]} at chosen threshold")
    
    ax.set(xlabel = "1 − specificity (false-positive rate)", ylabel = "Sensitivity (true-positive rate)",
           title = title, xlim = (0, 1), ylim = (0, 1.01))
    ax.legend(loc="lower right", fontsize = 8.5, frameon = False, title = "AUROC", title_fontsize = 8.5)
    style(ax)
    fig.tight_layout() # formatting
    fig.savefig(path, dpi = 300)
    plt.close(fig)

# Plotting calibration curve function
def plot_calibration(y, preds, path, title):
    fig, ax = plt.subplots(figsize = (6, 5.5))
    ax.plot([0, 1], [0, 1], color = "#b0af9e", lw = 1, ls = ":", label = "Perfect calibration")

    # plot for each model with observed vs predicted risk
    for name, p in preds.items():
        if name == "esi":
            continue # ESI is rank, not probability
        obs, pred = calibration_curve(y, p, n_bins = 10, strategy = "quantile")
        ax.plot(pred, obs, color = colours[name], lw = 1, marker = "o", ms = 2, label = labels[name])
    ax.set(xlabel = "Predicted risk of ICU admission", ylabel = "Observed proportion admitted to ICU",
           title = title, xlim = (0, 1), ylim = (0, 1))
    ax.legend(loc = "upper left", fontsize = 8.5, frameon = False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi = 300)
    plt.close(fig)

# plot calibration of primary model function
def plot_calibration_primary(y, p, path, title, intercept, slope):
    """Calibration of the primary model:
    smooth curve, binned points, and risk histogram
    """
    fig, (ax, axh) = plt.subplots(2, 1, figsize = (6, 6.5), sharex = True,
                                  gridspec_kw = {"height_ratios": [4, 1]})
    ax.plot([0, 1], [0, 1], color = "#bab899", lw = 1, ls = ":", label = "Perfect calibration")

    # smooth curve: logistic regression of outcome on a spline of predicted risk
    smoother = make_pipeline(SplineTransformer(n_knots = 5, degree = 3, knots = "quantile"),
                             LogisticRegression(C = 1.0, max_iter = 1000))
    smoother.fit(p.reshape(-1, 1), y)
    lo, hi = np.quantile(p, [0.01, 0.99])
    grid = np.linspace(lo, hi, 200).reshape(-1, 1)
    ax.plot(grid, smoother.predict_proba(grid)[:, 1], color = colours[primary], lw = 1, label = "Smoothed")

    # bin points
    obs, pred = calibration_curve(y, p, n_bins = 10, strategy = "quantile")
    ax.scatter(pred, obs, color = colours[primary], s = 10, zorder = 3, label = "Deciles")

    ax.text(0.97, 0.05, f"Intercept {intercept:.2f}\nSlope {slope:.2f}",
            transform = ax.transAxes, ha = "right", va = "bottom", fontsize = 9)
    ax.set(ylabel = "Observed proportion admitted to ICU", title = title, xlim = (0, 1), ylim = (0, 1))
    ax.legend(loc = "upper left", fontsize = 8.5, frameon = False)
    style(ax)

    # distribution of predicted risks (wide bins so none are too small)
    axh.hist(p, bins = 20, range = (0, 1), density = True, color = colours[primary], alpha = 0.7)
    axh.set(xlabel = "Predicted risk of ICU admission", ylabel = "Density of stays")
    style(axh)

    fig.tight_layout()
    fig.savefig(path, dpi = 300)
    plt.close(fig)


# Precision recall curve function

def plot_pr(y, preds, path, title):
    fig, ax = plt.subplots(figsize = (6, 5.5))
    ax.axhline(y.mean(), color = "#b0af9e", lw = 1, ls = ":", label = f"Chance ({y.mean():.2f})")

    # plot for each model with AUPRC in legend
    for name, p in preds.items():
        prec, rec, _ = precision_recall_curve(y, p)
        is_esi = name == "esi"
        ax.plot(rec, prec, color = colours[name], lw = 1 if is_esi else 1.4, ls = "--" if is_esi else "-",
                drawstyle = "steps-post", label = f"{labels[name]} ({average_precision_score(y, p):.3f})")
    ax.set(xlabel = "Sensitivity (recall)", ylabel = "Positive predictive value (precision)",
           title = title, xlim = (0, 1), ylim = (0, 1.01))
    ax.legend(loc = "lower left", fontsize = 8.5, frameon = False, title = "AUPRC", title_fontsize = 8.5)
    
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi = 300)
    plt.close(fig)


# Descriptive tables

# descriptive table function
def describe_groups(rows_cohort, rows_X, groups_masks, extra = None):
    """Descriptive table with one column per group, aggregate only
    Counts below min_cell are written as text, and where one level of multilevel variable is hidden,
    the next smallest level in that column is also hidden
    Hidden count not found by subtraction
    """

    esi = rows_cohort["acuity"].map({1: "ESI 1", 2: "ESI 2", 3: "ESI 3 to 5", 4: "ESI 3 to 5",
                                     5: "ESI 3 to 5"}).fillna("ESI missing").values
    arrival = {c: c.replace("arrival_", "Arrival: ").replace("_", " ") for c in rows_X if c.startswith("arrival_")}
    flags = {"male": "Male", "triage_bypassed": "Triage bypassed", "pain_unable": "Pain unable to be assessed",
             "cc_ich": "Complaint: ICH / head bleed", "cc_sdh_sah": "Complaint: SDH / SAH",
             "cc_transfer": "Complaint: transfer", "cc_impact": "Complaint: high-energy impact",
             "cc_altered_mental": "Complaint: altered mental status", "cc_fall": "Complaint: fall"}
    continuous = {"age": "Age, years", "heartrate": "Heart rate, bpm", "sbp": "Systolic BP, mmHg",
                  "resprate": "Respiratory rate, /min", "o2sat": "O2 saturation, %", "pain_score": "Pain score"}

    def count(m, g):
        n, total = int((m & g).sum()), int(g.sum())
        return f"{n} ({100 * n / total:.1f}%)" if n >= min_cell else f"fewer than {min_cell}"

    def median_iqr(values, g):
        v = values[g]
        v = v[~np.isnan(v)]
        if len(v) < min_cell:
            return "not shown"
        return f"{np.median(v):.0f} ({np.percentile(v, 25):.0f} to {np.percentile(v, 75):.0f})"

    # extra = {(section, characteristic): one value per group}
    # placed after stay count
    table = {}
    for i, (col, g) in enumerate(groups_masks.items()):
        g = np.asarray(g)
        out = {("Stays", ""): f"{int(g.sum())}" if g.sum() >= min_cell else f"fewer than {min_cell}"}
        for key, values in (extra or {}).items():
            out[key] = values[i]
        
        for name, label_ in continuous.items():
            if name in rows_cohort:
                values = rows_cohort[name].values.astype(float)
                out[("Continuous, median (IQR)", label_)] = median_iqr(values, g)
                out[("Missing, n (%)", label_)] = count(np.isnan(values), g)
        
        for name, label_ in flags.items():
            if name in rows_X:
                out[("Flags, n (%)", label_)] = count(rows_X[name].values == 1, g)
        
        # multi-level variables with secondary suppression
        for block, levels in [("ESI, n (%)", {l: esi == l for l in ["ESI 1", "ESI 2", "ESI 3 to 5", "ESI missing"]}),
                              ("Arrival, n (%)", {lab: rows_X[c].values == 1 for c, lab in arrival.items()})]:
            cells = {l: count(m, g) for l, m in levels.items()}
            sizes = {l: int((m & g).sum()) for l, m in levels.items()}
            hidden = [l for l in cells if cells[l].startswith("fewer")]
            shown = [l for l in cells if l not in hidden and sizes[l] > 0]
            
            if len(hidden) == 1 and shown:
                cells[min(shown, key = sizes.get)] = "suppressed (protects small cell)"
            for l, v in cells.items():
                out[(block, l)] = v
        
        table[col] = out
    
    t = pd.DataFrame(table)
    t.index = pd.MultiIndex.from_tuples(t.index, names = ["section", "characteristic"])
    return t

# Characteristics table function
def characteristics_table(train, test, cohort):
    """Training vs test set characteristics (TRIPOD+AI item 20b)
    """
    
    X = pd.concat([train["X"], test["X"]])
    rows_cohort = cohort.loc[X.index]
    is_test = np.r_[np.zeros(len(train["X"]), bool), np.ones(len(test["X"]), bool)]
    y = np.r_[train["y"].values, test["y"].values]
   
    # two columns only: adding ICU/no ICU columns would let a hidden cell be found by subtraction
    masks = {"Training set": ~is_test, "Test set": is_test}
    patients = np.r_[train["groups"].values, test["groups"].values]
    extra = {("Patients", ""): [str(len(np.unique(patients[m]))) for m in masks.values()],
             ("ICU within 24 h, n (%)", ""): [f"{int(y[m].sum())} ({100 * y[m].mean():.1f}%)" for m in masks.values()]}
    
    return describe_groups(rows_cohort, X, masks, extra)

# Missed ICU admissions table function
def missed_table(eval_cohort, X, y, p, threshold):
    """ICU admissions flagged vs missed by the primary model at the decision threshold
    """

    icu = y == 1
    masks = {"ICU, flagged": icu & (p >= threshold), "ICU, missed": icu & (p < threshold)}
    h = eval_cohort["hours_to_icu"].values.astype(float)
    extra = {("Hours to ICU, median (IQR)", ""): [
        f"{np.median(h[m]):.1f} ({np.percentile(h[m], 25):.1f} to {np.percentile(h[m], 75):.1f})"
        if m.sum() >= min_cell else "not shown" for m in masks.values()]}
    
    return describe_groups(eval_cohort, X, masks, extra) 
    

# Decision curve

# Net benefit function
def net_benefit(y, p, thresholds):
    """Net benefit = true positives/n - false positives/n x odds of the threshold
    """
    # p = predicted risk
    # y = true outcome
    # thresholds = thresholds being evaluated
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)

# Decision curve plotting function
def plot_decision_curve(y, preds, path, title, only = None, threshold = None):
    """Decision curve: net benefit of each model vs 'treat-all' and 'treat-none'
    """

    # thresholds from 0.05 to 0.8 in increments of 0.01
    thr = np.round(np.arange(0.05, 0.81, 0.01), 2)
    prev = y.mean()
    # treat all -> prevalence minus false positives weighted by threshold odds
    # treat none -> always zero net benefit
    treat_all = prev - (1 - prev) * thr / (1 - thr)
    table = pd.DataFrame({"threshold": thr, "treat_all": treat_all, "treat_none": 0.0})

    # figure with net benefit for each model and ESI rules
    fig, ax = plt.subplots(figsize = (6.5, 5))
    ax.plot(thr, treat_all, color = "#8a8984", lw = 1.2, label = "Treat all as ICU")
    ax.axhline(0, color = "#b0af9e", lw = 1.2, ls = ":", label = "Treat none")

    # shading for clinically relevant range clinical_range
    ax.axvspan(*clinical_range, color = "#e8eef8", alpha = 0.6, zorder = 0,
               label = f"Clinically relevant range ({clinical_range[0]:.2f} to {clinical_range[1]:.2f})")
     
    for name, p in preds.items():
        if name == "esi":
            continue # ESI is a rank, not probability
        nb = net_benefit(y, p, thr)
        table[labels[name]] = nb # table keeps all models
        # figure shows every model, or only those listed in only
        if only is None or name in only:
            ax.plot(thr, nb, color = colours[name], lw = 1 , label = labels[name])

    # chosen decision threshold line
    if threshold is not None:
        ax.axvline(threshold, color = "#555555", lw = 1, alpha = 0.8)
        ax.text(threshold - 0.01, 0.48, f"Chosen threshold ({threshold:.2f})",
                ha = "right", va = "center", fontsize = 8, color = "#555555")

    # ESI rules as fixed strategies -> bypassed counts as most urgent, as in esi_score
    if "esi" in preds:
        # flag patients who meet rule -> compute net benefit at all thresholds
        # plot
        for (rule, cut), ls in zip(esi_rules.items(),["--", "-."]):
            flagged = (preds["esi"] >= cut).astype(float) # 1 = sent to ICU by the rule
            nb = net_benefit(y, flagged, thr)
            table[rule] = nb
            ax.plot(thr, nb, color = colours["esi"], lw = 1.6, ls = ls, label = rule)

    ax.set(xlabel = "Threshold probability of ICU admission", ylabel = "Net benefit",
           title = title, xlim = (0.05, 0.8), ylim = (-0.05, prev + 0.05))
    ax.legend(loc = "upper right", fontsize = 8.5, frameon = False)
    style(ax)
    fig.tight_layout() # formatting
    fig.savefig(path, dpi = 300)
    plt.close(fig)
    return table


# Subgroups

# Race/ethnicity grouping function
def race_group(race):
    """Detailed race/ethnicity categories from MIMIC into broader groups
    """


    race = str(race).upper()
    if race.startswith("WHITE"):
        return "White"
    if race.startswith("BLACK"):
        return "Black"
    if race.startswith("HISPANIC") or "LATINO" in race:
        return "Hispanic/Latino"
    if race.startswith("ASIAN"):
        return "Asian"
    return "Other/unknown"

# Subgroup table function
def subgroup_table(eval_cohort, X, y, p, esi, threshold, groups):
    """Performance of primary model (and ESI) within each patient subgroup
    95% CIs come from a patient-level bootstrap WITHIN each subgroup so small
    subgroups get correctly wide intervals. The gain CI is paired: model and ESI
    are scored on the same resamples
    """

    # definitions of subgroups
    defs = {
        "Triage": np.where(X["triage_bypassed"] == 1, "Bypassed", "Normally triaged"),
        "Sex": np.where(X["male"] == 1, "Male", "Female"),
        "Age": np.where(eval_cohort["age"].values >= 65, "65+", "18-64"),
        "Race": eval_cohort["race"].map(race_group).values,
    }

    # transferred patients are special case
    # transfer subgroup only exists when cc_transfer flag is feature seen in feature sets B and C
    if "cc_transfer" in X:
        defs["Transfer"] = np.where(X["cc_transfer"] == 1, "Transferred in", "Not transferred")

    # loop through subgroups and levels
    # compute bootstrap CIs
    # fixed order -> tables and forest plot read same for every run
    order = {"Triage": ["Normally triaged", "Bypassed"], "Sex": ["Female", "Male"], "Age": ["18-64", "65+"],
             "Race": ["Asian", "Black", "Hispanic/Latino", "White", "Other/unknown"],
             "Transfer": ["Not transferred", "Transferred in"]}

    rows = []
    for variable, group_labels in defs.items():
        variable_rows = []
        present = set(pd.unique(group_labels))
        levels = [l for l in order.get(variable, []) if l in present] or list(pd.unique(group_labels))
        
        for level in levels:
            m = group_labels == level
            n = int(m.sum())
            # stays below min_cell written as text so it does not reach .csv
            row = {"subgroup": variable, "level": level,
                   "stays": n if n >= min_cell else f"fewer than {min_cell}"}
            n_icu = int(y[m].sum())
            if n < min_cell or n_icu < min_cell or (n - n_icu) < min_cell:
                row["note"] = f"suppressed (fewer than {min_cell} stays or events)"

            else:
                ys, ps, es, gs = y[m], p[m], esi[m], np.asarray(groups)[m]
                boot_model, boot_gain = [], []
                for idx in patient_bootstrap(gs, n_boot):
                    a_model, a_esi = safe_auc(ys[idx], ps[idx]), safe_auc(ys[idx], es[idx])
                    boot_model.append(a_model)
                    boot_gain.append(a_model - a_esi)
                model_lo, model_hi = ci(boot_model)
                gain_lo, gain_hi = ci(boot_gain)
                row.update({"icu_rate": ys.mean(),
                            "auroc_model": safe_auc(ys, ps), "auroc_model_ci_low": model_lo,
                            "auroc_model_ci_high": model_hi,
                            "auroc_esi": safe_auc(ys, es),
                            "gain_vs_esi": safe_auc(ys, ps) - safe_auc(ys, es),
                            "gain_ci_low": gain_lo, "gain_ci_high": gain_hi,
                            **classification_metrics(ys, ps, threshold)})

            variable_rows.append(row)

        # secondary suppression -> levels on one variable add to total stays
        # when exactly one level is hidden its count can be found by subtraction
        # hide next smallest level count to stop this
        
        hidden = [r for r in variable_rows if isinstance(r["stays"], str)]
        if len(hidden) == 1:
            shown = [r for r in variable_rows if not isinstance(r["stays"], str)]
            if shown:
                smallest = min(shown, key = lambda r: r["stays"])
                smallest ["stays"] = "suppressed (protects small cell)"
        
        rows.extend(variable_rows)

    return pd.DataFrame(rows)

# Add in subgroup analysis

# Forest plot function
def plot_subgroups(sub, path, title, overall = None):
    """Forest plot of AUROC gain over ESI (primary model minus ESI) in each subgroup,
    paired 95% CIs
    Suppressed rows (no gain estimate) left out
    """

    t = sub[sub["gain_vs_esi"].notna()].reset_index(drop = True)
    # first row at top
    ys = np.arange(len(t))[::-1]
    # CI exlcudes 0
    sig = (t["gain_ci_low"] > 0) | (t["gain_ci_high"] < 0)
    col = np.where(sig, colours[primary], "#b5b4ad")

    fig, ax = plt.subplots(figsize = (6.5, 0.32 * len(t) + 1.4))
    ax.hlines(ys, t['gain_ci_low'], t["gain_ci_high"], color = col, lw = 1.8)
    ax.scatter(t["gain_vs_esi"], ys, color = col, s = 22, zorder = 3)
    ax.axvline(0, color = "#8a8984", lw = 0.9)
    
    if overall is not None:
        ax.axvline(overall, color = colours[primary], lw = 0.9, ls = "--", alpha = 0.7)

    # plot legend
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color = colours[primary], lw = 1.8, marker = "o", ms = 5,
                      label = "95% CI excludes 0"),
                Line2D([0], [0], color = "#b5b4ad", lw = 1.8, marker = "o", ms = 5,
                       label = "95% CI includes 0 (uncertain)")]

    if overall is not None:
        handles.append(Line2D([0], [0], color = colours[primary], lw = 0.9, ls = "--", alpha = 0.7,
                              label = f"Overall gain ({overall:.3f})"))
    ax.legend(handles = handles, loc = "upper center", bbox_to_anchor = (0.5, -0.16),
              ncol = 3, fontsize = 8, frameon = False)

    # separators between variables
    for i in range(1, len(t)):
        if t.loc[i, "subgroup"] != t.loc[i - 1, "subgroup"]:
            ax.axhline(ys[i] + 0.5, color = "#e3e2dc", lw = 0.8)

    # formatting
    ax.set_yticks(ys, [f"{s}: {l}" for s, l in zip(t["subgroup"], t["level"])], fontsize = 8.5)
    ax.tick_params(axis = "y", length = 0)
    ax.set_xlabel("AUROC gain over ESI (logistic regression minus ESI, paired 95% CI)", fontsize = 9)
    ax.set_ylim(-0.7, ys.max() + 1.3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis = "x", alpha = 0.25, linewidth = 0.6)
    ax.set_axisbelow(True)

    fig.suptitle(title, fontsize = 11, x = 0.5)
    fig.tight_layout()
    fig.savefig(path, dpi = 300, bbox_inches = "tight")
    plt.close(fig)


# Sensitivity analysis for direct arrivals

# Sensitivity analysis function
def sensitivity_direct(train, test, models, cohort):
    """Sensitivity analysis: transferred-in patients removed from training AND evaluation.
    The primary model is refitted with same hyperparameters on direct arrivals only,
    then compared with ESI on the same patients, with a paired patient bootstrap.
    """

    # filter training data to contain only direct arrivals
    # no transfer flags
    keep_tr = train["X"]["cc_transfer"] == 0
    xtr = train["X"][keep_tr].drop(columns = "cc_transfer") # flag is constant once transfers are removed
    ytr = train["y"][keep_tr].values
    gtr = train["groups"][keep_tr]
    model = clone(models[primary]) # same settings, unfitted

    # final: fit on training direct arrivals, predict test direct arrivals
    # dev: out-of-fold
    if mode == "final":
        keep_te = test["X"]["cc_transfer"] == 0
        x = test["X"][keep_te].drop(columns = "cc_transfer")
        y = test["y"][keep_te].values
        g = test["groups"][keep_te].values
        p = model.fit(xtr, ytr).predict_proba(x)[:, 1]
    else:
        x, y, g = xtr, ytr, gtr.values
        p = out_of_fold(model, xtr, ytr, gtr)

    # ESI scores for those same patients
    esi = esi_score(cohort, x.index)
    boot_model, boot_esi = [], []
    # paired bootstrap resamples for 95% CIs of AUROC and difference vs ESI
    for idx in patient_bootstrap(g, n_boot):
        boot_model.append(safe_auc(y[idx], p[idx]))
        boot_esi.append(safe_auc(y[idx], esi[idx]))
    boot_model, boot_esi = np.array(boot_model), np.array(boot_esi)
    diff = boot_model - boot_esi

    # point estimates
    auc_model, auc_esi = safe_auc(y, p), safe_auc(y, esi)
    return pd.DataFrame([{
        "analysis": "direct arrivals only (transfers excluded)",
        "stays": len(y), "patients": len(np.unique(g)), "icu_rate": y.mean(),
        "auroc_model": auc_model, "model_ci_low": ci(boot_model)[0], "model_ci_high": ci(boot_model)[1],
        "auroc_esi": auc_esi, "esi_ci_low": ci(boot_esi)[0], "esi_ci_high": ci(boot_esi)[1],
        "difference": auc_model - auc_esi, "diff_ci_low": ci(diff)[0], "diff_ci_high": ci(diff)[1],
    }])

# Run

def main():
    # hide library warnings to keep output readable
    warnings.filterwarnings("ignore")
    assert mode in ("dev", "final"), 'mode must be "dev" or "final"'
    train, test, cohort, models, fs = load()
    print(f"Feature set {fs}, {search_type} search, models: {list(models)}")

    # out-of-fold training predictions
    # used to choose thresholds (both modes) and as evaluation data in dev mode
    Xtr, ytr, gtr = train["X"], train["y"].values, train["groups"]
    print("Computing out-of-fold training predictions ...")
    oof = {name: out_of_fold(m, Xtr, ytr, gtr) for name, m in models.items()}
    thresholds = {name: threshold_for_recall(ytr, p, target_recall) for name, p in oof.items()}


    # Evaluation data

    # for final run
    if mode == "final":
        print("\n*** Final mode: evaluate the held-out testing set. Run only once. ***\n")
        X, y, groups = test["X"], test["y"].values, test["groups"].values
        preds = {name: m.predict_proba(X)[:, 1] for name, m in models.items()}
    else:
        print("\nDev mode: evaluate out-of-fold training predictions (test set untouched).\n")
        X, y, groups = Xtr, ytr, gtr.values
        preds = dict(oof)
    preds["esi"] = esi_score(cohort, X.index)
    eval_cohort = cohort.loc[X.index]


    # Point estimates

    # computing metrics for each model and ESI
    rows = []
    for name, p in preds.items():
        row = {"model": labels[name], "auroc": safe_auc(y, p), "auprc": average_precision_score(y, p)}
        # excludes ESI from Brier score, calibration slope, classification metrics as it is a rank, not probability
        if name != "esi":
            row.update({"brier": brier_score_loss(y, p), "calibration_intercept": calibration_intercept(y, p),
                        "calibration_slope": calibration_slope(y, p),
                        "threshold": thresholds[name], **classification_metrics(y, p, thresholds[name])})
        
        rows.append(row)

    # ESI rules as yes/no classifier at cut offs
    for rule, cut in esi_rules.items():
        rows.append({"model": rule, **classification_metrics(y, preds["esi"], cut)})
    metrics = pd.DataFrame(rows).set_index("model")


    # Bootstrap CIs (same patient resamples for every model -> paired comparisons)
    
    # Bootstrap resamples for 95% CIs of AUROC and differences vs ESI and primary model
    print(f"Bootstrapping {n_boot} patient resamples ...")
    
    # every metric in performance table gets 95% CI from same resamples
    boot = {name: [] for name in preds}
    boot_all = {name: [] for name in list(preds) + list(esi_rules)}
    
    for idx in patient_bootstrap(groups, n_boot):
        yb = y[idx]
        
        for name, p in preds.items():
            pb = p[idx]
            auc = safe_auc(yb, pb)
            boot[name].append(auc)
            draw = {"auroc": auc, "auprc": average_precision_score(yb, pb) if len(np.unique(yb)) == 2 else np.nan}
            if name != "esi":
                draw.update({"brier": brier_score_loss(yb, pb), "calibration_intercept": calibration_intercept(yb, pb),
                             "calibration_slope": calibration_slope(yb, pb),
                             **classification_metrics(yb, pb, thresholds[name])})
            
            boot_all[name].append(draw)
        
        for rule, cut in esi_rules.items():
            boot_all[rule].append(classification_metrics(yb, preds["esi"][idx], cut))
   
    # convert to arrays for CI calculation
    boot = {k: np.array(v) for k, v in boot.items()}
    for name, draws in boot_all.items():
        draws = pd.DataFrame(draws)
        for metric in draws.columns:
            metrics.loc[labels.get(name, name), [f"{metric}_ci_low", f"{metric}_ci_high"]] = ci(draws[metric])

    # paired comparisons of AUROC differences against ESI and primary model
    comparisons = []
    for ref in ("esi", primary):
        for name in models:
            if name == ref or ref not in preds:
                continue
            diff = boot[name] - boot[ref]
            lo, hi = ci(diff)
            # paired two-sided p-value: proportion of resamples where difference is <= 0 or >= 0
            # use whichever is smaller, multiplied by 2
            comparisons.append({"model": labels[name], "compared_with": labels[ref],
                                "auroc_difference": safe_auc(y, preds[name]) - safe_auc(y, preds[ref]),
                                "ci_low": lo, "ci_high": hi,
                                "p_two_sided": min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))})
    comparisons = pd.DataFrame(comparisons)


    # Subgroups (primary model)
    print("Bootstrapping subgroups...")
    subgroups = subgroup_table(eval_cohort, X, y, preds[primary], preds["esi"], thresholds[primary], groups) \
        if primary in preds else pd.DataFrame()


    # Sensitivity analysis: direct arrivals only
    print("Sensitivity analysis: refitting without transferred patients ...")
    sensitivity = sensitivity_direct(train, test, models, cohort)


    # Save
    results_dir.mkdir(parents = True, exist_ok = True)

    # feature set B is main analysis -> others get own file name
    tag = mode if fs == "B" else f"{mode}_{fs}"

    # save results to CSV files
    metrics.round(3).to_csv(results_dir / f"eval_{tag}_metrics.csv")
    comparisons.round(4).to_csv(results_dir / f"eval_{tag}_comparisons.csv", index = False)
    subgroups.round(3).to_csv(results_dir / f"eval_{tag}_subgroups.csv", index = False)
    sensitivity.round(3).to_csv(results_dir / f"eval_{tag}_sensitivity.csv", index = False)
    
    pd.Series(thresholds, name = "threshold").round(4).to_csv(results_dir / f"eval_{tag}_thresholds.csv")

    # figures
    # roc
    where = "test set" if mode == "final" else "out-of-fold, training set"
    lr_point = None

    if primary in preds:
        lr_point = (1 - metrics.loc[labels[primary], "specificity"], metrics.loc[labels[primary], "sensitivity"])
    plot_roc(y, preds, metrics["auroc"].rename(index = {v: k for k, v in labels.items()}).to_dict(),
             results_dir / f"fig_{tag}_roc.png", f"ROC curves ({where})", point = lr_point)

    # precision recall curve
    plot_pr(y, preds, results_dir / f"fig_{tag}_pr.png", f"Precision-recall curves ({where})")

    # descriptive tables
    # train vs test characteristics
    characteristics_table(train, test, cohort).to_csv(results_dir / "characteristics.csv")
    
    if primary in preds:
        missed_table(eval_cohort, X, y, preds[primary], thresholds[primary]).to_csv(
            results_dir / f"eval_{tag}_missed_icu.csv"
        )

    # calibration slope
    plot_calibration(y, preds, results_dir / f"fig_{tag}_calibration.png", f"Calibration ({where})")
    pd.to_pickle({"y": y, "groups": groups, "index": X.index, "preds": preds, "thresholds": thresholds},
                 processed / f"predictions_{tag}.pkl")


    if primary in preds:
        plot_calibration_primary(y, preds[primary], results_dir / f"fig_{tag}_calibration_primary.png",
                                 f"Calibration, {labels[primary]} ({where})",
                                 metrics.loc[labels[primary], "calibration_intercept"],
                                 metrics.loc[labels[primary], "calibration_slope"])

    # decision curve
    decision = plot_decision_curve(y, preds, results_dir / f"fig_{tag}_decision_curve.png",
                                   f"Decision curve ({where})")
    decision.round(4).to_csv(results_dir / f"eval_{tag}_decision_curve.csv", index = False)
    if primary in preds:
        plot_decision_curve(y, preds, results_dir / f"fig_{tag}_decision_curve_primary.png",
                            f"Decision curve, {labels[primary].lower()} ({where})",
                            only = [primary], threshold = thresholds[primary])

    # net benefit summary for clinical_range
    if primary in preds:
        in_range = decision["threshold"].between(*clinical_range)
        rule_cols = [c for c in decision.columns if c.startswith("ESI rule")]
        alternatives = decision.loc[in_range, ["treat_all", "treat_none"] + rule_cols].max(axis = 1)
        lr_nb = decision.loc[in_range, labels[primary]]
        beats = lr_nb > alternatives
        summary = pd.DataFrame([{
            "range": f"{clinical_range[0]:.2f} to {clinical_range[1]:.2f}",
            "share_of_thresholds_lr_best": beats.mean(),
            "lr_best_from": decision.loc[in_range][beats]["threshold"].min() if beats.any() else np.nan,
            "lr_best_to": decision.loc[in_range][beats]["threshold"].max() if beats.any() else np.nan,
            "mean_nb_gain_over_best_alternative": (lr_nb - alternatives).mean()
        }])

        summary.round(3).to_csv(results_dir / f"eval_{tag}_decision_summary.csv", index = False)
        print("\nDecision curve within clinically relevant range:")
        print(summary.round(3).to_string(index = False))

    # subgroup plots
    if len(subgroups) and "gain_vs_esi" in subgroups:
        overall = comparisons.loc[(comparisons["model"] == labels[primary]) &          
                                  (comparisons["compared_with"] == labels["esi"]), "auroc_difference"]
        
        plot_subgroups(subgroups, results_dir / f"fig_{tag}_subgroups.png",
                       f"Gain over ESI by subgroup, {labels[primary].lower()} ({where})",
                       overall = overall.iloc[0] if len(overall) else None)

    # Print summary
    pd.set_option("display.width", 200)
   
    show = ["auroc", "auroc_ci_low", "auroc_ci_high", "auprc", "brier", "calibration_intercept",
            "calibration_slope", "sensitivity", "specificity", "ppv", "flagged_%"]
    print(f"\nPerformance ({where}) -> thresholds set for {target_recall:.0%} recall on training data:")
    print(metrics[show].round(3).to_string())
    print("\nAUROC differences (paired bootstrap 95% CI):")
    print(comparisons.round(3).to_string(index = False))
    print(f"\nSubgroups, {labels.get(primary, primary)}:")
    cols = [c for c in ["subgroup", "level", "stays", "icu_rate", "auroc_model", "auroc_model_ci_low",
                        "auroc_model_ci_high", "auroc_esi", "gain_vs_esi", "gain_ci_low", "gain_ci_high",
                        "sensitivity", "specificity", "note"] if c in subgroups]
    print(subgroups[cols].round(3).to_string(index = False))
    print("\nSensitivity analysis (direct arrivals only):")
    print(sensitivity.round(3).T.to_string(header = False))
    print(f"\nSaved results/eval_{tag}_*.csv and results/fig_{tag}_*.png")

if __name__ == "__main__":
    main()
