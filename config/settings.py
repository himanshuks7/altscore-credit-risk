"""
AltScore Configuration Settings

Centralizes all project configuration including database connections,
file paths, model parameters, and API settings.
"""

import os
from urllib.parse import quote
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Project Paths
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
MODELS_DIR = PROJECT_ROOT / "models" / "artifacts"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================
# Database Configuration
# ============================================================
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "database": os.getenv("DB_NAME", "altscore"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", ""),
}

DATABASE_URL = (
    f"postgresql://{DB_CONFIG['user']}:{quote(DB_CONFIG['password'], safe='')}"
    f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)

# ============================================================
# AWS S3 Configuration
# ============================================================
S3_CONFIG = {
    "bucket_name": os.getenv("S3_BUCKET", "altscore-credit-risk"),
    "region": os.getenv("AWS_REGION", "ap-south-1"),
    "raw_prefix": "raw/",
    "processed_prefix": "processed/",
}

# ============================================================
# Kaggle Dataset Identifiers
# ============================================================
KAGGLE_DATASETS = {
    "home_credit": {
        "competition": "home-credit-default-risk",
        "type": "competition",
        "description": "Primary dataset - 7 tables with alternative credit data",
    },
    "give_me_credit": {
        "competition": "GiveMeSomeCredit",
        "type": "competition",
        "description": "Benchmark dataset - Traditional credit scoring features",
    },
}

# ============================================================
# Home Credit Table Schema
# ============================================================
HOME_CREDIT_TABLES = {
    "application_train": {
        "filename": "application_train.csv",
        "primary_key": "SK_ID_CURR",
        "description": "Main application data with TARGET variable",
        "expected_rows": 307511,
    },
    "application_test": {
        "filename": "application_test.csv",
        "primary_key": "SK_ID_CURR",
        "description": "Test application data (no TARGET)",
        "expected_rows": 48744,
    },
    "bureau": {
        "filename": "bureau.csv",
        "primary_key": "SK_ID_BUREAU",
        "foreign_key": "SK_ID_CURR",
        "description": "Client credits from other financial institutions",
        "expected_rows": 1716428,
    },
    "bureau_balance": {
        "filename": "bureau_balance.csv",
        "primary_key": None,
        "foreign_key": "SK_ID_BUREAU",
        "description": "Monthly balances of bureau credits",
        "expected_rows": 27299925,
    },
    "previous_application": {
        "filename": "previous_application.csv",
        "primary_key": "SK_ID_PREV",
        "foreign_key": "SK_ID_CURR",
        "description": "Previous loan applications at Home Credit",
        "expected_rows": 1670214,
    },
    "POS_CASH_balance": {
        "filename": "POS_CASH_balance.csv",
        "primary_key": None,
        "foreign_key": "SK_ID_CURR",
        "description": "Monthly POS and cash loan balance snapshots",
        "expected_rows": 10001358,
    },
    "installments_payments": {
        "filename": "installments_payments.csv",
        "primary_key": None,
        "foreign_key": "SK_ID_CURR",
        "description": "Repayment history for previous Home Credit loans",
        "expected_rows": 13605401,
    },
    "credit_card_balance": {
        "filename": "credit_card_balance.csv",
        "primary_key": None,
        "foreign_key": "SK_ID_CURR",
        "description": "Monthly credit card balance snapshots",
        "expected_rows": 3840312,
    },
}

# ============================================================
# Model Configuration
# ============================================================
MODEL_CONFIG = {
    "target_column": "TARGET",
    "id_column": "SK_ID_CURR",
    "test_size": 0.2,
    "random_state": 42,
    "n_optuna_trials": 50,
    "xgboost_params": {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "scale_pos_weight": 11.5,  # ~8% default rate → 92/8 ≈ 11.5
    },
}

# ============================================================
# Scoring Configuration
# ============================================================
SCORE_CONFIG = {
    "base_score": 600,
    "pdo": 20,  # Points to Double the Odds
    "min_score": 300,
    "max_score": 900,
    "risk_tiers": {
        "A_Prime": (750, 900),
        "B_Near_Prime": (650, 749),
        "C_Subprime": (500, 649),
        "D_Deep_Subprime": (300, 499),
    },
}

# ============================================================
# MLflow Configuration
# ============================================================
MLFLOW_CONFIG = {
    "tracking_uri": os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    "experiment_name": "altscore-credit-risk",
    "model_registry_name": "altscore-xgboost",
}

# ============================================================
# API Configuration
# ============================================================
API_CONFIG = {
    "host": os.getenv("API_HOST", "0.0.0.0"),
    "port": int(os.getenv("API_PORT", "8000")),
    "title": "AltScore Credit Scoring API",
    "version": "1.0.0",
}
