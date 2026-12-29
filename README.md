# Telco Customer Churn: who is about to leave?

A learning project: predict which customers of a phone/internet company will cancel ("churn"), find out **why**,
and turn the predictions into a **call list** for a retention team.

- **Data:** [Telco Customer Churn (IBM sample)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7,043 customers, 26.5% churned
- **Main model:** LightGBM (gradient boosting), tuned with Optuna
- **Compared against:** majority-class baseline, logistic regression, random forest, CatBoost
- **Explained with:** SHAP

## Results at a glance

| | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| **Tuned LightGBM (main)** | **0.848** | **0.668** |
| CatBoost | 0.845 | 0.660 |
| Logistic regression | 0.843 | 0.635 |
| Do-nothing baseline | 0.500 | 0.265 |

- **Call the riskiest 20%** → 2 in 3 calls reach a real churner (2.5× better than random), covering **half of all churners**.
- **Biggest churn drivers:** month-to-month contract, short tenure, fiber-optic internet, no online security / tech support, paying by electronic check.
- **Surprise:** logistic regression is almost as good. The patterns are simple and add up feature by feature.

Full write-up with charts: **[reports/results.md](reports/results.md)**

## Project layout

```
gdboost1_churn_predict/
├── README.md               you are here
├── CLAUDE.md               context for AI assistants working on the project
├── requirements.txt        exact library versions
├── data/
│   ├── README.md           what every column means + data quirks
│   ├── raw/                original CSV (never edited)
│   └── processed/          cleaned train / val / test (.parquet), made by notebook 01
├── notebooks/              run in order
│   ├── 01_data_processing.ipynb   clean, add features, split 60/20/20
│   ├── 02_model_training.ipynb    baselines, random forest, LightGBM, CatBoost, Optuna
│   └── 03_evaluation.ipynb        test scores, confusion matrices, call budget, SHAP
├── src/
│   ├── config.py           shared settings (paths, random seed, split sizes, call budget)
│   └── plotting.py         shared chart style
├── models/                 trained models (.joblib), made by notebook 02
├── reports/
│   ├── results.md          results write-up
│   ├── *.csv               score tables
│   └── figures/            every chart
└── docs/
    ├── decisions.md        every decision and why
    ├── glossary.md         all the terms, in plain words
    └── improvements.md     how to make it better
```

## How to run it

```bash
# 1. create and activate the project's own Python environment
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)

# 2. install the libraries
pip install -r requirements.txt

# 3. open the notebooks and run 01 -> 02 -> 03 in order
jupyter notebook notebooks/
```

In **VS Code**: open a notebook, click *Select Kernel* (top right) → *Python Environments* → `.venv`.

The first time it runs, notebook 01 downloads the dataset from Kaggle into `data/raw/` (needs internet, no Kaggle account).
After that it uses the saved file.

Notebook 02 takes about 4 minutes (the Optuna tuning); the others take seconds.
The notebooks are saved **with their outputs**, so you can read every result without running anything.

## Read next
1. [docs/glossary.md](docs/glossary.md): if a word is unfamiliar
2. The three notebooks: every step has a plain-English note above it
3. [docs/decisions.md](docs/decisions.md): why each choice was made
4. [reports/results.md](reports/results.md): the full results
5. [docs/improvements.md](docs/improvements.md): what to try next
