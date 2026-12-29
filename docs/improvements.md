# How this project could be improved

Ordered roughly from "most useful" to "nice to have". Each one says **what**, **why**, and **what to expect**.

The main lesson from the results: the models are all within ~0.01 AUC of each other, and tuning added
~0.008. **More model-fiddling won't move the needle much.** The big wins come from better decisions about
*how the model is used*, and from *better data*.

---

## A. Make better use of the model (biggest real-world impact)

### 1. Pick the call budget by money, not by a round number
**What:** give each outcome a value: e.g. a call + discount costs $20, a saved customer is worth $500,
and an offer convinces 1 in 5 churners to stay. Compute expected profit for every cut-off and pick the best.
**Why:** "Call 20%" was an arbitrary budget. The table in notebook 03 already shows the trade-off; adding money
turns it into a clear answer.
**Expect:** the same model, but a better-justified cut-off. Easy to add: about 15 lines in notebook 03.

### 2. Predict who can be *saved*, not just who will leave
**What:** run an experiment: call a random half of the flagged customers, leave the other half alone, and compare
churn. Then model the *difference* a call makes ("uplift modelling").
**Why:** some flagged people leave no matter what; some would have stayed anyway. Calls are only worth it for
the ones in between. Our model can't tell these groups apart.
**Expect:** a much better use of the budget, but it needs new data from a real experiment.

### 3. Check the probabilities are honest (calibration)
**What:** plot "predicted risk" vs "actual churn rate" (scikit-learn: `CalibrationDisplay`).
**Why:** if the model says 30%, about 30% of those customers should churn. This matters as soon as you use the
probabilities for money calculations (idea 1).
**Expect:** a quick check; fix with `CalibratedClassifierCV` if it's off.

---

## B. Better features and data

### 4. Drop features that do nothing
**What:** remove `Partner`, `DeviceProtection`, `num_addon_services` (SHAP ≈ 0) and maybe `gender`; retrain.
**Why:** simpler model, same score, easier to explain. A good exercise in proving a feature is useless.
**Expect:** same AUC (±0.002).

### 5. Try more meaningful features
- **Price change:** `MonthlyCharges − avg_monthly_spend`. Did their bill go up recently? (A rise often triggers leaving.)
- **New-customer flag:** `tenure ≤ 6`. SHAP showed the first months are the danger zone.
- **Has any support-type add-on:** `OnlineSecurity or TechSupport`. Both lowered risk.
**Expect:** small gains at best (the model can already find most of this), but good practice. Keep a feature only if
cross-validation says it helps.

### 6. Get richer data (the real ceiling)
**What:** in a real company: number of support calls or complaints, outages, data usage trends, recent price changes,
competitor offers in the area.
**Why:** our 20 columns are a snapshot of plan details. What predicts churn best is usually *behaviour over time*.
**Expect:** this is where big jumps (e.g. 0.85 → 0.90 AUC) would come from.

### 7. Use time properly
**What:** build the data as "what we knew at the start of month M" → "did they leave in month M+1", and test on
a *later* month than training.
**Why:** that's how the model would really be used. A random split can look better than reality.
**Expect:** more honest (probably slightly lower) scores. Needs dated data; this dataset has none.

---

## C. Better modelling and evaluation (small gains, good learning)

### 8. Retrain the final model on train + validation (80%)
**What:** after all choices are made, refit tuned LightGBM on train + val with the same settings, then score test.
**Why:** 33% more data to learn from. (Pick the budget cut-off *before* refitting, on validation predictions.)
**Expect:** +0.00 to +0.01 AUC.

### 9. Compare models with repeated cross-validation instead of one validation set
**What:** 5-fold CV repeated 3–5 times for every model; report mean ± spread.
**Why:** the validation set has only 374 churners; differences of 0.005 are within its noise. Repeated CV gives a
fairer ranking.
**Expect:** a more trustworthy scoreboard (it may show the models are tied).

### 10. Blend models
**What:** average the probabilities of tuned LightGBM, CatBoost and logistic regression.
**Why:** different models make different mistakes; averaging cancels some out.
**Expect:** +0.002 to +0.008 AUC. Cheap to try.

### 11. Tune CatBoost and logistic regression too
**What:** Optuna for CatBoost (`depth`, `l2_leaf_reg`) and logistic regression (`C`, the penalty strength).
**Why:** only LightGBM got tuned, so the comparison slightly favours it.
**Expect:** small gains; might close the tiny gap.

### 12. Tune a bit more of LightGBM
**What:** add `reg_lambda` (penalty on extreme values) and `learning_rate` to the Optuna search; more trials.
**Expect:** very small gains (tuning already gave most of what it can).

---

## Suggested order if you want to keep learning
1. **Idea 4** (drop useless features). Quick, and teaches you to test whether a feature matters.
2. **Idea 1** (profit-based cut-off). Connects the model to a real decision.
3. **Idea 3** (calibration). One chart, an important concept.
4. **Idea 9** (repeated CV). Learn how much model rankings wobble.
5. **Idea 10** (blending). A fun, easy win.
