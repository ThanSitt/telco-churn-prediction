# Glossary: the terms used in this project, in plain words

**Churn**: a customer leaving (cancelling). Here: 1 = left, 0 = stayed.

**Feature**: one input column the model uses (tenure, Contract, ...).

**Target**: the column we want to predict (`Churn`).

**Category / categorical column**: a column holding a fixed set of labels instead of numbers (e.g. Contract = Month-to-month / One year / Two year).

**One-hot encoding**: turning one category column into several yes/no (1/0) columns, one per label. Needed for models that only understand numbers (logistic regression, scikit-learn's random forest).

**Scaling**: putting number columns on a similar range (mean 0, spread 1) so no column dominates just because its numbers are bigger.

**Feature engineering**: building new columns from existing ones (here: average monthly spend, number of add-ons).

---

**Train / validation / test split**: three separate groups of customers.
- *Train* (60%): the model learns from it.
- *Validation* (20%): used to compare models and make choices.
- *Test* (20%): locked away; used once at the end for an honest score.

**Stratified split**: a split that keeps the same share of churners (26.5%) in every group.

**Data leakage**: when information from the test set (or from the future) sneaks into training, making scores look better than they'll be in real life.

**Overfitting / memorising**: the model learns the training customers' quirks instead of general patterns. Great on training data, worse on new customers.

**Random seed**: a fixed starting number for anything random, so results are the same every run.

---

**Baseline**: a deliberately simple model that sets the "score to beat".

**Majority class**: always predicting the most common answer ("stays").

**Logistic regression**: gives each feature a weight, adds them up, turns the total into a probability. Simple and easy to explain.

**Decision tree**: a flowchart of yes/no questions ("Contract = month-to-month?" → "tenure < 12?" → ...) ending in a prediction.

**Random forest**: many decision trees, each trained on a random sample, that vote.

**Gradient boosting**: trees built **one after another**, each fixing the mistakes the previous ones still make. LightGBM and CatBoost are two popular, fast versions.

**Learning rate**: how big a correction each new boosting tree is allowed to make. Small (0.02) = cautious, needs more trees, usually better.

**Early stopping**: keep adding trees while the validation score improves; stop once it hasn't improved for a while (here 100 trees), and keep the best point.

**Log loss**: an error score for probabilities. It punishes being confidently wrong. Lower is better.

**Hyperparameter**: a setting we choose *before* training (number of leaves, learning rate...), as opposed to what the model learns itself.

**`num_leaves`**: how many end-points each LightGBM tree may have. 2 leaves = a single yes/no question per tree.

**`min_child_samples`**: the fewest customers allowed in a tree's end-point. Bigger = rules must hold for more people = less memorising.

**`subsample` / `colsample_bytree`**: each tree sees only a random share of the customers (rows) / columns. Adds healthy randomness.

**Optuna**: a tool that tries hyperparameter combinations smartly. It learns from earlier tries which areas look promising.

**Cross-validation (5-fold)**: split the training data into 5 parts; train on 4, test on the 5th; rotate 5 times; average. A more reliable score than one single split.

---

**Probability / risk score**: the model's output for a customer, e.g. 0.73 = "73% likely to leave".

**Cut-off / threshold**: the score above which we say "flag as churner". 0.5 is the default; a business budget can set another.

**ROC-AUC**: the chance that a random churner gets a higher risk score than a random stayer. 0.5 = coin flip, 1.0 = perfect.

**PR-AUC (average precision)**: summarises precision across every possible cut-off. Random guessing scores the churn rate (0.265). Higher is better.

**Confusion matrix**: a 2×2 table of what the model said vs. what really happened:
- *True positive*: flagged and really churned ("caught churner").
- *False positive*: flagged but stayed ("false alarm").
- *False negative*: not flagged but churned ("missed churner").
- *True negative*: not flagged and stayed.

**Precision**: of the customers we flagged, the share who really churn. "How clean is our call list?"

**Recall**: of all customers who churn, the share we flagged. "How many churners did we reach?"

**Lift**: how many times better than random. Precision ÷ churn rate. 2.5× = our call list has 2.5 times more churners than a random list.

**Gains chart**: share of churners reached (up) vs. share of customers called, riskiest first (right).

**Bootstrap**: re-drawing the test customers at random (with repeats) many times and re-scoring, to see how much a score wobbles by luck.

---

**SHAP**: explains a single prediction as a sum of pushes: start from the average risk, each feature pushes up (towards churn) or down (towards staying). The pushes add up exactly to the model's score.

**Mean |SHAP|**: the average size of a feature's push, ignoring direction. Used as "how important is this feature overall".

**Log-odds**: the model's internal scale before it's turned into a probability. SHAP values are in this unit; just read the sign (direction) and size (strength).
