# Results

All numbers come from the executed notebooks. Test set = 1,409 customers never used for any choice (374 of them churned).

## 1. The short version
- The main model (**tuned LightGBM**) ranks customers well: **test ROC-AUC 0.848, PR-AUC 0.668**.
- If the retention team **calls the riskiest 20%** of customers, **2 out of 3 calls reach a real churner**
  (vs 1 in 4 at random), and those calls reach **half of all churners**.
- **Contract type and tenure** drive churn most. Month-to-month, brand-new, fiber-optic customers without
  security/support add-ons who pay by electronic check are the riskiest.
- Surprise: a plain **logistic regression is almost as good** (0.843). The churn patterns here are simple
  and add up one feature at a time, so fancy models have little extra to find.

## 2. Model scores

| Model | Test ROC-AUC | Test PR-AUC | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|---|---|
| **LightGBM (tuned), main model** | **0.848** | **0.668** | 0.840 | 0.649 |
| CatBoost | 0.845 | 0.660 | 0.839 | 0.650 |
| Logistic regression | 0.843 | 0.635 | 0.836 | 0.643 |
| Random forest | 0.839 | 0.644 | 0.835 | 0.637 |
| LightGBM (default settings) | 0.839 | 0.626 | 0.836 | 0.635 |
| Majority class (do-nothing baseline) | 0.500 | 0.265 | 0.500 | 0.265 |

![Model comparison on validation](figures/02_model_comparison.png)

**How to read it**
- All real models beat the baseline by a mile, but are **within ~0.01 of each other**.
- **Is LightGBM's lead real?** A bootstrap (1,000 re-draws of the test set) puts its lead over logistic regression
  at **+0.005, plausible range −0.001 to +0.011**. It came out ahead in 95% of re-draws, so it's *probably*
  slightly better, but only just. The model's own ROC-AUC could be anywhere from **0.825 to 0.868** with a
  different set of customers.
- **Tuning helped**: default → tuned LightGBM went 0.839 → 0.848 ROC-AUC and 0.626 → 0.668 PR-AUC on test.
- Test scores are slightly higher than validation scores for *every* model. That's normal wobble between two
  groups of 1,409 customers, not a problem.

## 3. What tuning found

| Setting | Best value | Meaning |
|---|---|---|
| num_leaves | **2** | each tree asks **one** yes/no question about one feature |
| min_child_samples | 46 | each rule must cover at least 46 customers |
| subsample | 0.75 | each tree sees a random 75% of customers |
| colsample_bytree | 0.80 | each tree sees a random 80% of columns |
| trees | 1,007 | from cross-validation early stopping |

5-fold cross-validation ROC-AUC: **0.846 (defaults) → 0.854 (tuned)**.

![Optuna tuning history](figures/02_optuna_history.png)

**Why `num_leaves = 2` matters:** a 2-leaf tree can't combine features ("fiber AND new customer"). The best
model uses no combinations at all. Each feature pushes risk up or down **on its own**, and the pushes add up.
That's exactly how logistic regression works, which explains why it nearly ties.

Early stopping in action (default LightGBM): training error keeps falling, validation error bottoms out at 148 trees.

![Early stopping](figures/02_early_stopping.png)

## 4. Turning scores into action: the call list

![ROC and PR curves](figures/03_roc_pr_curves.png)

The budget cut-off was chosen on the validation set (80th percentile of scores = **0.515**) and applied unchanged to test.

| Plan | Cut-off | Calls | Real churners reached | False alarms | Missed churners | Precision | Share of churners reached | Lift |
|---|---|---|---|---|---|---|---|---|
| Cut-off 0.5 | 0.500 | 300 | 195 | 105 | 179 | 65% | 52% | 2.4x |
| Call riskiest 10% | 0.635 | 143 | 109 | 34 | 265 | 76% | 29% | 2.9x |
| **Call riskiest 20%** | **0.515** | **279** | **186** | **93** | **188** | **67%** | **50%** | **2.5x** |
| Call riskiest 30% | 0.393 | 438 | 261 | 177 | 113 | 60% | 70% | 2.2x |
| Call riskiest 40% | 0.287 | 573 | 296 | 277 | 78 | 52% | 79% | 1.9x |

![Confusion matrices](figures/03_confusion_matrices.png)

- At this model's scores, 0.5 already flags ~21% of customers, so the 0.5 and "top 20%" matrices look alike.
  That's a coincidence of this data; with a different budget the cut-off moves a lot (0.29 – 0.63 in the table).
- **The trade-off:** bigger budget → more churners reached, but each call is less likely to hit one.
  Which row to pick is a business question (cost of a call/offer vs value of a saved customer).

![Gains chart](figures/03_gains_chart.png)

## 5. What drives churn (SHAP)

![SHAP importance](figures/03_shap_importance.png)

![SHAP by category](figures/03_shap_by_category.png)

Average push on churn risk (positive = towards leaving, negative = towards staying):

| Driver | Raises risk | Lowers risk |
|---|---|---|
| **Contract** (biggest) | Month-to-month **+0.61** | One year −0.37, **Two year −1.07** |
| **InternetService** | Fiber optic **+0.37** | DSL −0.29, No internet −0.29 |
| **OnlineSecurity** | No **+0.24** | Yes −0.22 |
| **PaymentMethod** | Electronic check **+0.20** | Mailed check / bank / card ≈ −0.10 |
| **TechSupport** | No **+0.15** | Yes −0.15 |
| **MultipleLines** | No phone service +0.18, Yes +0.13 | No −0.15 |

![SHAP numeric features](figures/03_shap_numeric.png)

- **tenure**: the first months are the danger zone (1 month: +1.5). Risk falls steadily; 5+ years: strong push down.
- **MonthlyCharges**: bills above ~75–80 a month raise risk.
- **TotalCharges**: very small totals (new customers) raise risk; overlaps with tenure.

**Barely or never used:** `Partner` and `DeviceProtection` (0), our engineered `num_addon_services` (0.002),
`gender` (0.006). The add-on count adds nothing because the model already sees each add-on separately.
The other engineered feature, `avg_monthly_spend`, is mid-table (0.10, 11th of 21).

### One customer
![One customer explained](figures/03_shap_one_customer.png)

The riskiest test customer (92% risk, and they did churn): 1 month tenure, month-to-month, fiber, no online
security, electronic check, high bill. Every major push points towards leaving. An agent could target exactly these points.

## 6. Honest caveats
- **Small data:** 1,409 test customers, 374 churners. Differences of ±0.01 in AUC can be luck.
- **Predicting who leaves ≠ predicting who can be saved.** Some flagged customers would leave whatever we do;
  some would stay anyway. Knowing who a call actually *changes* needs an experiment (see [improvements](../docs/improvements.md)).
- **This is a snapshot**, not a timeline. Real churn models predict *next month* from *past* behaviour, and
  should be tested on a later time period.
- SHAP explains **what the model learned**, not cause and effect. "Two-year contract lowers risk" doesn't prove
  that pushing someone onto a contract would keep them.
