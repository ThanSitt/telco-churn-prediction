"""Settings shared by every notebook.

Kept in one file so the notebooks can never disagree, e.g. about the random seed
or where the data lives. Change a value here and every notebook picks it up.
"""
from pathlib import Path

# ---- Folders -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # the project folder
RAW_CSV = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = ROOT / "data" / "processed"         # cleaned train/val/test files
MODELS_DIR = ROOT / "models"                        # saved trained models
FIGURES_DIR = ROOT / "reports" / "figures"          # saved charts
REPORTS_DIR = ROOT / "reports"

# ---- Experiment settings -------------------------------------------------
SEED = 42            # fixed randomness -> same split and same models every run
TARGET = "Churn"     # the column we predict (1 = customer left, 0 = stayed)

TEST_SIZE = 0.20     # 20% locked away until the very end
VAL_SIZE = 0.20      # 20% for comparing models and early stopping
                     # -> the remaining 60% is used for training

CALL_BUDGET = 0.20   # retention team can afford to call the riskiest 20%

# The six optional extras a customer can add to an internet plan.
ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
