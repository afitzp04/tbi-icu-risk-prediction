
# A machine learning approach to predicting ICU admission in traumatic brain injury patients using emergency department clinical data

 This project uses ML models to predict ICU admission within 24 hours for adults with a TBI from emergency department data. Admission outcome is predicted using only information available at the time of triage and built from MIMIC-IV-ED 2.2 and linked to MIMIC-IV 3.1 databases using unique and de-identified patient identifiers.
 
 Five models are compared with the nurse-assigned Emergency Severity Index (ESI): logistic regression, random forest, XGBoost, LightGBM, and MLP. They are evaluated with paired bootstrap confidence intervals, calibration, decision curve analysis, subgroup and sensitivity analysis, and explained with SHAP and an explanatory logistic regression.

## Summarised sequence of steps

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# put MIMIC files into data/ (see Data setup)
# run exploration.ipynb notebook as first pass

python src/preprocessing.py

# run exploration.ipynb notebook as second pass (see step 3 for which cells)

python src/models.py
python src/eval.py # dev mode

# run "Explore models genuinely differ" cell in exploration.ipynb

python src/explainability.py
python src/eval.py # final mode

# ablation and its notebook cell are run last (see step 8)
```

## Repository layout

```
notebooks/
    exploration.ipynb      cohort building, outcome, missingness, cleaning,
                           feature flags, saves the cohort used by every script

src/
    preprocessing.py       builds features, splits via patient (70/30),
                           defines preprocessor fitted inside cross-validation

    models.py              tunes and trains five models with patient grouped
                           cross validation
    
    eval.py                evaluates models against ESI (dev or final mode)
    
    explainability.py      SHAP (logistic regression and XGBoost) and adjusted
                           odds ratios
    
    flag_check.py          training-set check of how much gain comes from bypass flag

results/                   aggregate tables (.csv) and figures (.png) only

data/                      (not committed due to data usage agreements)
    mimic-iv-ed-2.2/ed/    raw MIMIC-IV-ED files
    mimic-iv-3.1/hosp/     raw MIMIC-IV hosp files
    mimic-iv-3.1/icu/      raw MIMIC-IV icu files
    interim/               cohort.pkl from the notebook
    processed/             train.pkl, test.pkl
    models/                fitted models (.joblib)

requirements.txt
```

## Dependencies

Tested with Python 3.12 on macOS

As seen in requirements.txt file:

| Package | Version | Function |
| --- | --- | --- |
| pandas | 3.0.6 | data loading, cohort building|
| numpy | 2.5.3 | numerical|
| scipy | 1.18.1 | Spearman correlation, randomised-search distributions, Wald p-values |
| scikit-learn | 1.9.1 | preprocessing, logistic regression, random forest, MLP, cross-validation |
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

### 1. Exploration (first pass)
- Restart and run cells of the `exploration.ipynb` notebook up to and including `"Summarise and save explorations:"`
- Builds cohort (2,801 stays, 2,717 patients) and saves `data/interim/cohort.pkl` and `results/attrition.csv`


### 2. Pre-processing
```bash
python src/preprocessing.py
```
- Builds features and patient-level splits
- Saves `data/processed/train.pkl` and `test.pkl`
- Prints 1,960 training stays (1,901 patients) and 841 test stays (816 patients) with 0 patients in both sets


### 3. Exploration (second pass)
- Keep the same kernel running from the first pass, or rerun the first pass cells
- Run only these cells, which require `train.pkl` or cohort in memory:
    - `"Chief complaint terms"`
    - `"Training baseline figure for reference"`
    - `"Deaths: descriptive"`
- Do not use Run All, as the other two cells need files created in later steps (see steps 5 and 8)


### 4. Models
```bash
python src/models.py
```
- Tunes five models (slowest step to run)


### 5. Evaluation (dev)
```bash
python src/eval.py # mode = "dev"
```
- Runs in development mode (`mode = "dev"`) to evaluate out of fold predictions on training set only
- Compares all five models with ESI baseline given to patients by nurses
- Reports on AUROC and AUPRC with 95% CIs
- Saves `results/eval_<mode>_*.csv` and figures `results/fig_<mode>_roc.png`, `_calibration.png`, `_decision_curve.png`
- Anything with patient-level data is saved to uncommitted folder data/processed
- Run notebook cell `"Explore models genuinely differ"`, which requires `predictions_dev.pkl`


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
- Run evaluation again but using `mode = "final"` to test on held out test set that has been untouched
- Saves `results/eval_final_*.csv` and `results/fig_final_*.png`
- Run only when all code is finished -> cannot be changed based on test results

### 8. Additional analyses
Each run changes settings in `src/preprocessing.py` and overwrites `train.pkl` and `test.pkl`

| Analysis | Settings | Then run |
| --- | --- | --- |
| Feature set A | `feature_set = "A"`, `drop_esi = False` | `preprocessing.py`, `models.py` |
| Feature set C | `feature_set = "C"`, `drop_esi = False` | `preprocessing.py`, `models.py` |
| ESI ablation | `feature_set = "B"`, `drop_esi = True` | `preprocessing.py`, `models.py`, `eval.py` (dev and final) |

- Refits all five models without four ESI columns, i.e., 21 features, on the same split
- Then run the notebook cell `"Ablation figures combined"` with `mode` set to `"dev"` or `"final"`
    - It requires main and ablation predictions for that mode -> run steps 5 and 7 first
- Saves `ablation_<mode>.csv` and `fig_<mode>_ablation_roc.png`

### 9. Bypass flag check
```bash
python src/flag_check.py
```
- Added after main analysis, and uses training data only, so it can be run at any time after `models.py`
- Needs feature set B with ESI (`drop_esi = False`), and stops with error otherwise
- Compares ESI, ESI plus the triage bypass flag, and the full model on out-of-fold predictions, with paired bootstrap CIs
- Prints results only and saves nothing

### 10. Restore defaults
- Set `feature_set = "B"` and `drop_esi = False` and rerun `python src/preprocessing.py`
- The patient split is unchanged, but the notebook and `explainability.py` read `train.pkl`, which must hold feature set B

## Settings

Each file has settings block at the top that can be changed for rerunning the script and those following it accordingly

| Script | Setting | Values | Effect |
| --- | --- | --- | --- |
| exploration.ipynb | `admitted_only` | `True` (default) / `False` | Admitted patients only / all ED TBI visits |
| exploration.ipynb | `icu_windows_hours` | `24` (default) | Outcome window as hours after ED arrival|
| preprocessing.py | `feature_set` | `"A"`, `"B"` (default), `"C"` | A = triage variables, B = A + chief complaint flags, C = B + derived vital sign features|
| preprocessing.py | `drop_esi` | `False` (default) / `True` | Ablation -> remove the ESI columns (saved under feature set `B_noesi`)|
| models.py | `search_type` | `"random"` (default) / `"grid"` | Randomised search (40 settings per model) / small grids |
| eval.py | `mode` | `"dev"` (default) / `"final"` | Development -> out of fold training set only / Final -> held out test set |
| eval.py | `target_recall` | `0.80` | Sensitivity to choose decision thresholds |
| eval.py, explainability.py | `search_type` | must match models.py | Which saved models to load |

- `mode = "final"` is run once for feature set B, and ablation (`B_noesi`) is evaluated separately on the same test set

## Outputs

Listed in docstrings at beginning of each script:

| Script | Saved to `results/` |
| --- | --- |
| exploration.ipynb | `attrition.csv`, `fig_icu_timing.png`, `fig_triage_boxplots.png`, `missingness.csv`, `chief_complaint_terms.csv`, `ablation_<mode>.csv`, `fig_<mode>_ablation_roc.png` |
| models.py | `cv_results_<feature_set>_<search_type>.csv` |
| eval.py | `eval_<mode>_metrics.csv`, `eval_<mode>_comparisons.csv`, `eval_<mode>_subgroups.csv`, `eval_<mode>_sensitivity.csv`, `eval_<mode>_thresholds.csv`, `eval_<mode>_decision_curve.csv`, `fig_<mode>_roc.png`, `fig_<mode>_calibration.png`, `fig_<mode>_decision_curve.png`, `eval_<mode>_decision_summary.csv`, `eval_<mode>_missed_icu.csv`, `characteristics.csv`, `fig_<mode>_calibration_primary.png`, `fig_<mode>_decision_curve_primary.png`, `fig_<mode>_pr.png`, `fig_<mode>_subgroups.png`, `fig_<mode>_pr.png` |
| explainability.py | `shap_lr_importance.csv`, `shap_comparison.csv`, `explanatory_odds_ratios.csv`, `fig_shap_lr_bar.png`, `fig_shap_lr_summary.png`, `fig_odds_ratios.png`, `shap_lr_importance_grouped.csv`, `shap_comparison_grouped.csv`, `fig_shap_lr_bar_grouped.png` |

... where `<mode>` is either `"dev"` or `"final"`
- Fitted models go to `data/models/` and patient-level predictions go to `data/processed` to stick to data usage agreements and avoid committing to repository

## Reproducibility

- Fixed seed (`random_state = 42`) is used for the split, every cross-validation splitter, model, randomised search and bootstrap, so rerunning gives identical results
- Built-in checks will stop script when a patient's stay is duplicated, or a post-triage column reaches features, or a patient appears in both training and testing sets, or the split does not match the cohort already established and will print error
- Some small cells in `results/` were suppressed manually after the run, so a rerun will show different suppression in those files

## Running without MIMIC database access

MIMIC data cannot be shared, so without PhysioNet access the pipeline cannot be run on "real" data. The saved results and figures in `results/` show the outputs without identifying patient information.

With credentialled access, every result may be reproduced by following the Data setup and Running setup sections above. Rerunning regenerates the results files before the manual small-cell suppression, so some cells will show values that are suppressed in the committed files.

For those without access:
- the committed tables and figures in `results/` are the aggregate outputs of the full pipeline
- a recorded demonstration of the pipeline running end-to-end is available at: XXX

## Data usage

PhysioNet data usage agreement does not allow sharing MIMIC data with third parties. Therefore:
- Everything in `data/` (raw files, cohort, splits, models, patient-level predictions) is excluded using `.gitignore`
- Notebooks outputs (including head() previews of patient rows) are stripped before committing using `nbstripout`
- Aggregate results are committed, with counts under 10 suppressed and further cells suppressed by hand where small counts could be derived from totals or rates