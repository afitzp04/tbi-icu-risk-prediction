
# A machine learning approach to predicting ICU admission in traumatic brain injury patients using emergency department clinical data

 ML models predicting ICU admission within 24 hours for adults with a TBI who were admitted from the emergency department using only information available at the time of triage and built from MIMIC-IV-ED 2.2 and linked to MIMIC-IV 3.1 via unique patient identifiers.
 
 Five models are compared with the nurse-assigned Emergency Severity Index (ESI): logistic regression, random forest, XGBoost, LightGBM, MLP. They are evaluated using patient-level splits, paired bootstrap confidence intervals, calibration, decision curve analysis, subgroup analysis and sensitivity analysis. Explainability uses SHAP and an explanatory logistic regression.

## Quick start

Summarised sequence of steps required:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# put MIMIC files into data/ (see Data setup)
# run notebook as first pass

python src/preprocessing.py

# run notebook as second pass

python src/models.py
python src/eval.py # dev mode
python src/explainability.py
python src/eval.py # final mode
```

## Repository layout

```
notebooks/
    01_exploration.ipynb   cohort building, outcome, missingness, cleaning,
                           feature flags, saves the cohort used by every script

src/
    preprocessing.py       builds features, splits via patient (70/30),
                           defines preprocessor fitted inside cross-validation

    models.py              tunes and trains five models with patient grouped
                           cross validation
    
    eval.py                evaluates models against ESI (dev or final mode)
    
    explainability.py      SHAP (logistic regression and XGBoost) and adjusted
                           odds ratios

results/                   aggregate tables (.csv) and figures (.png) only

data/                      not committed due to Data governance
    mimic-iv-ed-2.2/ed/    raw MIMIC-IV-ED files
    mimic-iv-3.1/hosp/     raw MIMIC-IV hosp files
    mimic-iv-3.1/icu/      raw MIMIC-IV icu files
    interim/               cohort.pkl from the notebook
    processed/             train.pkl, test.pkl, patient-level predictions
    models/                fitted models (.joblib)

requirements.txt
```

## Dependencies

Tested with Python 3.12 on macOS

As seen in requirements.txt:

| Package | Version | Use |
| --- | --- | --- |
| pandas | 3.0.6 | data loading, cohort building |
| numpy | 2.5.3 | numerical |
| scipy | 1.18.1 | Spearman correlation, randomised-search distributions, Wald p-values |
| scikit-learn | 1.9.1 | preprocessing, logistic regression, random forest, MLP, cross-validation, metrics |
| xgboost | 3.4.1 | XGBoost model |
| lightgbm | 4.7.0 | LightGBM model |
| shap | 0.52.0 | SHAP explanations |
| matplotlib | 3.11.2 | figures |
| joblib | 1.6.0 | saving and loading fitted models |
| ipykernel | 7.3.0 | running notebook in environment |
| jupyterlab | 4.6.4 | opening notebook separate to VSCode |


## Repository setup

Create environment and install dependencies from requirements.txt file

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Select .venv interpreter as kernel to run notebook from VSCode/Jupyter etc

macOS (used in development) requires OpenMP for XGBoost and LightGBM
```bash
brew install libomp
```

## Data setup

Credentialled PhysioNet datasets cannot be redistributed according to data usage agreements
- `MIMIC-IV-ED 2.2`: edstays, triage, vitalsign, diagnosis
- `MIMIC-IV 3.1`: hosp/patients, hosp/admissions, icu/icustays

Place `.csv.gz` files as below as the code uses these folder names as pathways:
- `data/mimic-iv-ed-2.2/ed/edstays.csv.gz`
- `data/mimic-iv-ed-2.2/ed/triage.csv.gz`
- `data/mimic-iv-ed-2.2/ed/vitalsign.csv.gz`
- `data/mimic-iv-ed-2.2/ed/diagnosis.csv.gz`
- `data/mimic-iv-3.1/hosp/patients.csv.gz`
- `data/mimic-iv-3.1/hosp/admissions.csv.gz`
- `data/mimic-iv-3.1/icu/icustays.csv.gz`

## Running setup

### 1. Exploration (first pass):
- Restart and run cells of the `01_exploration.ipynb` notebook up to and including `"Summarise and save explorations:"`
- Builds cohort (2606 stays) and saves `data/interim/cohort.pkl` and `results/attrition.csv`


### 2. Pre-processing
```bash
python src/preprocessing.py
```
- Builds features and patient-level splits
- Saves `data/processed/train.pkl` and `test.pkl`
- Prints 1824 training stays and 782 test stays with zero patients in both sets


### 3. Exploration (second pass)
- Run remaining cells of `01_exploration.ipynb` i.e., `"Chief complaint terms"` and `"Training baseline figure for reference"` which require `train.pkl`


### 4. Models
```bash
python src/models.py
```
- Tunes five models (slowest step)


### 5. Evaluation (dev)
```bash
python src/eval.py # mode = "dev"
```
- Runs in dev mode (`mode = "dev"`) to evaluate out of fold predictions on training set only
- Compares all five models with ESI baseline
- Reports on AUROC and AUPRC with 95% CIs
- Saves `results/eval_<mode>_*.csv` and `results/fig_<mode>_roc.png`, `_calibration.png`, `_decision_curve.png`
- Anything with patient-level data is saved to uncommitted data/processed


### 6. Explainability
```bash
python src/explainability.py
```
- Uses training set only to compute SHAP values for logistic regression and XGBoost and compares them
- Fits separate unpenalised logistic regression for adjusted odds ratios with 95% CIs for interpretation
- Saves `results/shap_lr_importance.csv`, `shap_comparison.csv`, `explanatory_odds_ratios.csv`, `fig_shap_lr_bar.png`, `fig_shap_lr_summary.png`, `fig_odds_ratios.png`


### 7. Evaluation (final)
```bash
python src/eval.py # mode = "final"
```
- Run evaluation again but using `mode = "final"` to test on held out test set
- Saves `results/eval_final_*.csv` and `results/fig_final_*.png`
- Run only when all code is frozen, cannot be changed based on test results

## Settings

Each script has settings block at the top that can be changed for rerunning script and ones after it accordingly.

| Script | Setting | Values | Effect |
| --- | --- | --- | --- |
| notebook | `admitted_only` | `True` (default) / `False` | Admitted patients only / all ED TBI visits |
| notebook | `icu_windows_hours` | `24` (default) | Outcome window as hours after ED arrival|
| preprocessing.py | `feature_set` | `"A"`, `"B"` (default), `"C"` | A = triage variables, B = A + chief-complaint flags, C = B + derived vital sign features |
| preprocessing.py | `drop_esi` | `False` (default) / `True` | Ablation -> remove the ESI columns (saved under feature set `B_noesi`) |
| models.py | `search_type` | `"random"` (default) / `"grid"` | Randomised search (40 settings per model) / small grids |
| eval.py | `mode` | `"dev"` (default) / `"final"` | Dev: out-of-fold training predictions with test set untouched / Final: held-out test set |
| eval.py | `target_recall` | `0.80` | Sensitivity to choose decision thresholds |
| eval.py, explainability.py | `search_type` | must match models.py | Which saved models to load |

- `mode = "final"` is run once
- Thresholds were all chosen on training data so modelling decisions cannot be influenced by the test set

## Outputs



| Script | Saved to `results/` |
| --- | --- |
| notebook | `attrition.csv`, `fig_icu_timing.png`, `fig_triage_boxplots.png` |
| models.py | `cv_results_<feature_set>_<search_type>.csv` |
| eval.py | `eval_<mode>_metrics.csv`, `eval_<mode>_comparisons.csv`, `eval_<mode>_subgroups.csv`, `eval_<mode>_sensitivity.csv`, `eval_<mode>_thresholds.csv`, `eval_<mode>_decision_curve.csv`, `fig_<mode>_roc.png`, `fig_<mode>_calibration.png`, `fig_<mode>_decision_curve.png` |
| explainability.py | `shap_lr_importance.csv`, `shap_comparison.csv`, `explanatory_odds_ratios.csv`, `fig_shap_lr_bar.png`, `fig_shap_lr_summary.png`, `fig_odds_ratios.png` |

Fitted models go to `data/models/` and patient-level predictions to `data/processed` to adhere to data usage agreements and avoid committing

## Reproducibility

- Fixed seed (random_state = 42) is used for the split, every cross-validation splitter, model, randomised search and bootstrap, so rerunning gives identical results
- Built-in checks stops script when a patient's stay is duplicated, a post-triage column reaches features, a patient appears in both training and testing sets, or the split does not match the established cohort
- explainability.py checks its computed SHAP values against shap.LinearExplainer ensuring the difference is 0 and checks SHAP additivity

## Running without MIMIC

MIMIC data cannot be shared, so without PhysioNet access, the pipeline cannot be run on "real" data. The saved aggregate results and figures in `results/` show the outputs. ///////// synthetic or demo data

## Data Governance

PhysioNet Credentialed Data Use Agreement does not allow sharing MIMIC data with third parties, including online services. Therefore:
- everything in `data/` (raw files, cohort, splits, models, patient-level predictions) is excluded using `.gitignore`
- notebooks outputs are stripped before committing using `nbstripout`
- aggregate results are committed and subgroup cells with fewer than 10 stays are suppressed
