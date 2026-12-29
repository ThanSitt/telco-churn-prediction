# Data

## Where it comes from
**Telco Customer Churn** (IBM sample data), downloaded from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

It's a made-up but realistic dataset from a fictional phone + internet company: **7,043 customers**,
one row each, and whether they left in the last month (`Churn`).

## Folders
| Folder | What's inside | Who writes it |
|---|---|---|
| `raw/` | `WA_Fn-UseC_-Telco-Customer-Churn.csv`, the original file. **Never edit it.** | downloaded once |
| `processed/` | `train.parquet` (60%), `val.parquet` (20%), `test.parquet` (20%) | `notebooks/01_data_processing.ipynb` |

`processed/` can always be rebuilt from `raw/` by re-running notebook 01.

To re-download the raw file without a Kaggle login:
```
curl -L -o telco.zip https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn
```
(then unzip it into `data/raw/`)

## Columns

**About the customer**
| Column | Meaning | Values |
|---|---|---|
| customerID | Name tag (dropped: carries no pattern) | e.g. 7590-VHVEG |
| gender | | Female / Male |
| SeniorCitizen | 65 or older | 0 / 1 in raw file → turned into No / Yes |
| Partner | Has a partner | Yes / No |
| Dependents | Has dependents (kids, etc.) | Yes / No |

**Account**
| Column | Meaning | Values |
|---|---|---|
| tenure | Months as a customer | 0 – 72 |
| Contract | Contract length | Month-to-month / One year / Two year |
| PaperlessBilling | Gets bills online only | Yes / No |
| PaymentMethod | How they pay | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |
| MonthlyCharges | Current monthly bill | 18.25 – 118.75 |
| TotalCharges | Total billed so far | 0 – 8,684.80 (**stored as text in the raw file; 11 blanks**) |

**Services**
| Column | Meaning | Values |
|---|---|---|
| PhoneService | Has a phone line | Yes / No |
| MultipleLines | More than one phone line | Yes / No / No phone service |
| InternetService | Internet type | DSL / Fiber optic / No |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | The six optional internet add-ons | Yes / No / No internet service |

**Target (what we predict)**
| Column | Meaning | Values |
|---|---|---|
| Churn | Left in the last month | Yes / No in raw file → 1 / 0. **26.5% churned.** |

## Columns we added (notebook 01)
| Column | How it's made |
|---|---|
| avg_monthly_spend | TotalCharges ÷ tenure (for tenure = 0: MonthlyCharges) |
| num_addon_services | How many of the six internet add-ons are "Yes" (0 – 6) |

## Quirks found
- `TotalCharges` has 11 blank values `" "`. All belong to customers with `tenure = 0` (brand new, not yet
  billed), so they were filled with **0**.
- No other missing values.
- "No internet service" in the six add-on columns repeats the information in `InternetService = "No"`.
