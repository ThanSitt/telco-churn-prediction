# CLAUDE.md — context for working on this project

## What this is
A **learning project** (ML class): predict which telecom customers will leave ("churn") using the
IBM Telco Customer Churn dataset (Kaggle: `blastchar/telco-customer-churn`, 7,043 customers, 21 columns).
Main model is **LightGBM**; baselines are majority class, logistic regression, random forest; CatBoost is
the comparison model; Optuna tunes LightGBM; SHAP explains it.

## How to talk to the user
- The user is **learning**. Explain in **plain words, no jargon** (or define it in one short phrase), short
  but detailed. Justify every decision ("we did X because Y").
- Every number written in markdown (notebooks, docs) must match the executed notebook outputs.
- **Notebook format (user asked for it):** every code cell has a markdown note above it with **What** /
  **Why** / **Other options** (the last only where there was a real choice; key decisions go in a `>` quote
  block), and line-by-line `#` comments in plain words. One decision per cell; each notebook ends with a
  "Recap: decisions" table. Keep this style for any new cell.

## Layout
```
data/raw/            original CSV, never edited (notebook 01 downloads it from Kaggle if missing)
data/processed/      train/val/test .parquet, written by notebook 01 (git-ignored, rebuildable)
notebooks/           01_data_processing -> 02_model_training -> 03_evaluation (run in order)
src/config.py        shared settings: paths, SEED=42, split sizes, CALL_BUDGET=0.20, add-on columns
src/plotting.py      shared chart style + colours (colour-blind-checked palette) + save()
models/              trained models as .joblib, written by notebook 02 (git-ignored, rebuildable)
reports/             results.md + CSV score tables; reports/figures/ holds every chart (PNG)
docs/                decisions.md (why), glossary.md (terms), improvements.md (next steps)
```
Data flows one way: raw CSV -> 01 -> parquet -> 02 -> models + validation_scores.csv -> 03 -> test scores, figures.

## Running
Windows, Python 3.13, project venv at `.venv` (uv is not installed; pip + pinned `requirements.txt`).
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_processing.ipynb   # then 02, then 03
```
Notebook 02 takes ~4 min (Optuna: 60 trials x 5-fold CV). Others take seconds.
Notebooks import `src` via `sys.path.insert(0, "..")`, so they must run with `notebooks/` as the working folder
(Jupyter and VS Code do this by default).

## Rules (keep these)
- **Test set is touched only in notebook 03**, and only to measure. Every choice (model, cut-off) is made on
  train/validation. The budget cut-off is the 80th percentile of **validation** scores.
- Optuna tunes on **5-fold CV of the training set**, not on validation. The tuned model's tree count comes
  from CV (no early stopping on validation), so its validation score is clean.
- Raw data is never modified. All randomness uses `SEED` from `src/config.py`. Results are reproducible run-to-run.
- After editing a notebook, re-execute it (and the ones after it) so saved outputs stay in sync.
- Charts: use `use_style()`, colours from `src/plotting.py`, save with `save(fig, "<nn>_<name>")`.

## Current results (test set, 1,409 customers)
| Model | ROC-AUC | PR-AUC |
|---|---|---|
| LightGBM (tuned) — main | 0.848 | 0.668 |
| CatBoost | 0.845 | 0.660 |
| Logistic regression | 0.843 | 0.635 |
| Random forest | 0.839 | 0.644 |
| LightGBM (default) | 0.839 | 0.626 |
| Majority class | 0.500 | 0.265 |

Calling the riskiest 20% (cut-off 0.515): 279 calls, 186 real churners (67% precision, 2.5x random),
reaching 50% of all churners. Top SHAP drivers: Contract, tenure, InternetService, OnlineSecurity, MonthlyCharges.

Key findings: best `num_leaves` = 2 (single-question trees: churn effects simply add up, which is why logistic
regression nearly ties); the LightGBM-vs-logistic-regression gap (+0.005) is within noise (bootstrap).
`num_addon_services`, `Partner`, `DeviceProtection` are unused by the tuned model.

## Library gotchas (versions in requirements.txt)
- pandas 3: text columns load as `str` dtype, not `object`. Use `select_dtypes(exclude="number")`.
- LightGBM 4.7: `eval_set=` is deprecated in `.fit()`; use `eval_X=(...)`, `eval_y=(...)`.
- CatBoost: pass `allow_writing_files=False`, or it creates a `catboost_info/` folder.
- SHAP on LightGBM with category columns works through `shap.TreeExplainer(model)`; values may come back
  3-D on some versions (handled in notebook 03).
- Shell safety: don't `rm` with wildcards after `cd`; notebooks overwrite their own outputs anyway.
