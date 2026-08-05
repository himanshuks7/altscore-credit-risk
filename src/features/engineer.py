"""
Feature Engineering Module

Prepares the final dbt mart table for Machine Learning:
- Loads data from the PostgreSQL warehouse
- Handles missing value imputation (for non-tree models)
- Performs categorical encoding
- Splits into Train/Test sets
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.db import get_engine
from src.utils.logger import get_logger
from config.settings import PROCESSED_DATA_DIR

log = get_logger(__name__)


def load_scorecard_data() -> pd.DataFrame:
    """Load the final scorecard mart from PostgreSQL."""
    engine = get_engine()
    query = "SELECT * FROM marts.mart_credit_scorecard"
    
    log.info("Loading mart_credit_scorecard from PostgreSQL...")
    df = pd.read_sql(query, engine)
    log.info(f"Loaded {len(df):,} rows and {len(df.columns)} features.")
    
    return df


def preprocess_features(df: pd.DataFrame, is_training: bool = True) -> tuple:
    """Clean and encode features.
    
    Args:
        df: Input dataframe
        is_training: If True, fit encoders. If False, load encoders.
        
    Returns:
        Processed DataFrame and target Series.
    """
    log.info("Preprocessing features...")
    
    # Separate target and IDs
    y = df["target"] if "target" in df.columns else None
    
    # Drop columns not used for training
    cols_to_drop = ["sk_id_curr", "target"]
    X = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # 1. Handle Categorical variables (One-Hot Encoding)
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    log.info(f"Encoding categorical columns: {cat_cols}")
    
    # Convert booleans to int
    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    for col in bool_cols:
        X[col] = X[col].astype(int)
    
    # Get dummies for categoricals
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    # Align columns if scoring
    columns_path = PROCESSED_DATA_DIR / "model_columns.pkl"
    if is_training:
        # Save columns for inference time
        with open(columns_path, "wb") as f:
            pickle.dump(X.columns.tolist(), f)
    else:
        # Ensure exact same columns as training
        if columns_path.exists():
            with open(columns_path, "rb") as f:
                train_cols = pickle.load(f)
            
            # Add missing columns with 0
            for col in train_cols:
                if col not in X.columns:
                    X[col] = 0
            
            # Keep only training columns in exact order
            X = X[train_cols]
    
    # Note: We do NOT impute missing values here because XGBoost 
    # handles missing values natively (treats them as information).
    # If using Logistic Regression, we would add SimpleImputer here.
    
    log.info(f"Final feature matrix shape: {X.shape}")
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    """Split data into train and test sets, maintaining target distribution."""
    log.info(f"Splitting data (test_size={test_size})...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=42, 
        stratify=y
    )
    
    log.info(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")
    log.info(f"Train default rate: {y_train.mean():.2%} | Test default rate: {y_test.mean():.2%}")
    
    return X_train, X_test, y_train, y_test


def prepare_training_data():
    """End-to-end pipeline to prepare data for model training."""
    log.info("=" * 60)
    log.info("AltScore — Feature Engineering Pipeline")
    log.info("=" * 60)
    
    df = load_scorecard_data()
    X, y = preprocess_features(df, is_training=True)
    
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Save processed sets
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    log.info("Saving train/test sets to disk...")
    # Combine X and y for easier saving
    train_df = X_train.copy()
    train_df["target"] = y_train
    train_df.to_parquet(PROCESSED_DATA_DIR / "train.parquet", index=False)
    
    test_df = X_test.copy()
    test_df["target"] = y_test
    test_df.to_parquet(PROCESSED_DATA_DIR / "test.parquet", index=False)
    
    log.info("Feature engineering complete ✅")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    prepare_training_data()
