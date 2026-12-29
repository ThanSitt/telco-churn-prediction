# Decisions and why

Every choice made in this project, in plain words. Grouped by stage.
Unfamiliar word? See [glossary.md](glossary.md).

---

## Project setup

| Decision | Why |
|---|---|
| **A project-only Python environment (`.venv`)** | Keeps this project's libraries separate from everything else on the computer. Two projects needing different versions of a library won't break each other. (`uv` would also work, but it isn't installed; plain `venv` + `pip` needs nothing extra.) |
| **`requirements.txt` with exact versions** (`pandas==3.1.2`, ...) | Anyone (including future you) can rebuild the *exact* same setup and get the *same* numbers. Without pins, a library update could silently change results. |
| **Three notebooks, one per stage** (01 process → 02 train → 03 evaluate) | Matches the three parts of the project brief. Each notebook is short enough to read in one sitting, and you can re-run training without re-doing cleaning. |
| **Shared settings in `src/config.py`** | The random seed, file paths and split sizes live in one place, so the notebooks can never disagree. |
| **Shared chart style in `src/plotting.py`** | Every chart looks the same and uses colours that colour-blind readers can tell apart. |
| **Save cleaned data as Parquet, not CSV** | Parquet remembers column types. Our `category` columns stay categories; a CSV would turn them back into plain text. |
| **Fixed random seed (42) everywhere** | The split, the models and the tuning come out identical every run. We checked: re-running gave the exact same scores. |
| **Download from Kaggle's public link** | No Kaggle account or API key needed for a public dataset. |
| **Notebook 01 downloads the CSV itself, only if it's missing** | The project rebuilds from an empty `data/` folder on any computer, with no manual step to forget. It never overwrites an existing file, so the raw data stays untouched. |

---

## Data processing (notebook 01)

| Decision | Why |
|---|---|
| **Fill the 11 blank `TotalCharges` with 0** | All 11 are brand-new customers (`tenure = 0`) who haven't been billed yet. Their total really is 0, so this isn't a guess. Dropping them would throw away real customers. |
| **Drop `customerID`** | Every customer has a different one, so there is no pattern to learn. A model could only memorise it, which is useless for new customers. |
| **`SeniorCitizen` 0/1 → "No"/"Yes"** | Consistency: every other yes/no column uses words, so all of them get the same treatment. |
| **`Churn` "Yes"/"No" → 1/0** | Models need the answer as a number. |
| **Text columns → `category` type** | Tells the libraries "this column holds a fixed set of labels". LightGBM and CatBoost can then use them directly (no one-hot encoding needed), and it's faster and lighter. |
| **Keep "No internet service" as its own label** | It's real information (the customer has no internet). It repeats `InternetService = "No"`, but tree models aren't hurt by that. |
| **New feature: `avg_monthly_spend` = TotalCharges ÷ tenure** | The average bill over their whole time with us. If it differs from today's bill, their price changed, which might upset them. |
| **For `tenure = 0`, use `MonthlyCharges` as the average** | You can't divide by zero months. For someone brand new, their current bill is the best guess of their average. |
| **New feature: `num_addon_services`** (count of the 6 internet extras) | Idea: more extras = more tied in = less likely to leave. We counted only the six internet add-ons (security, backup, protection, support, TV, movies), not `MultipleLines`, which is a phone-plan detail rather than an extra. |
| **Create features *before* splitting** | Safe here because each new value uses only that customer's own row. Nothing leaks between train and test. (Anything that learns from *many* rows, like an average across customers, must be done *after* the split.) |
| **Split 60 / 20 / 20, stratified** | Train = learn. Validation = compare and choose. Test = final honest score, locked away. *Stratified* keeps the churn rate at 26.5% in every piece, so scores are comparable. |
| **Split in two cuts** (20% off for test, then 75/25 of the rest) | `train_test_split` only makes two pieces at a time. 75% of 80% = 60%, 25% of 80% = 20%. |

---

## Model training (notebook 02)

| Decision | Why |
|---|---|
| **Score with ROC-AUC and PR-AUC, not accuracy** | Only 26.5% churn, so "nobody churns" is already 73.5% accurate while catching zero churners. ROC-AUC checks how well the model **ranks** churners above stayers. PR-AUC focuses on how clean the list of flagged customers is. |
| **Majority-class baseline first** | Shows the "do nothing" score (ROC-AUC 0.50). Any real model must clearly beat it. |
| **Logistic regression: one-hot encoding + scaling, inside a Pipeline** | It only understands numbers, so categories become 0/1 columns. Scaling puts tenure (0–72) and TotalCharges (0–8,700) on the same footing, so its built-in penalty treats them fairly and training settles properly. The Pipeline guarantees new data gets the exact same preparation. |
| **Random forest: 500 trees, `min_samples_leaf=5`** | 500 trees gives stable votes. By default each tree grows until it memorises single customers; requiring 5 customers per leaf gives smoother, more trustworthy probabilities. |
| **LightGBM: learning rate 0.02, up to 5,000 trees, early stopping after 100 trees without improvement** | Small learning rate = many small, careful corrections (usually better). Early stopping picks the number of trees automatically and stops before the model starts memorising. |
| **Early stopping watches log loss, not AUC** | Log loss changes smoothly tree to tree, so it's a steadier "stop now" signal. AUC jumps around on 1,409 customers. |
| **CatBoost with the same early-stopping setup** | Fair comparison with LightGBM. `allow_writing_files=False` keeps it from cluttering the project folder. |
| **Tune with Optuna on 5-fold cross-validation of the training set, *not* on the validation set** | We try 60 settings. Judging them all on the same 1,409 validation customers would reward whichever got *lucky* on them. Cross-validation averages 5 different hold-out groups, so luck evens out. And the validation set stays untouched, giving a fair check afterwards. |
| **Trial 0 = LightGBM's default settings** | So we see exactly how much tuning gained (CV ROC-AUC 0.846 → 0.854). |
| **Widen `num_leaves` from 4–64 to 2–64 after the first run** | In the first run all five best trials landed on 4, the edge of the range. When the winner is on the edge, the true best may lie beyond it. Re-run: the best became 2 (the smallest possible). |
| **Tuned model: tree count from cross-validation, no early stopping on validation** | Keeps the validation set completely unused by the tuned model, so its validation score is honest. |
| **Main model = tuned LightGBM** | The project brief asks for LightGBM, and it scored best (by a hair). It's fast and handles categories directly. |
| **Save models with `joblib`** | Notebook 03 can load them without retraining. |

---

## Evaluation (notebook 03)

| Decision | Why |
|---|---|
| **Look at the test set only here, only to measure** | If the test set helped choose anything, its score would be too optimistic: we'd have tuned to it. |
| **Report every model on test, but choose using validation** | Seeing all models on test is useful information; the choice was already locked in before. |
| **Bootstrap the test set (1,000 re-draws)** | Shows how much scores wobble with a different group of customers. It tells us the LightGBM vs logistic regression gap (+0.005) is tiny and close to noise. |
| **Budget cut-off = 80th percentile of *validation* scores, then applied to test** | "Call the riskiest 20%" needs a score threshold. Choosing it on validation and just *applying* it to test avoids peeking. On test it flagged 19.8%, close to the 20% target. |
| **Also show 10%, 30%, 40% budgets** | The 20% cut-off (0.515) happened to sit right next to 0.5, so the two confusion matrices look alike. The table shows the real trade-off: more calls = more churners reached, but each call is less likely to hit one. |
| **Gains chart** | The easiest picture for a business reader: "call X% of customers, reach Y% of churners." |
| **SHAP with `TreeExplainer`, plus a check that pushes add up to the model's output** | Exact and fast for tree models. The check proves the explanation matches what the model really does. |
| **Average SHAP push per category label** (instead of only the default SHAP plots) | Answers the brief's question directly: *which contract and service options push churn up or down, and by how much?* |
| **Explain one customer** | Shows how SHAP could be used in practice: tell an agent *why* a customer is flagged. |
