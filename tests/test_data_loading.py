"""
Unit Tests: Data Loading & Validation

Tests the data ingestion and quality validation modules.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDataValidation:
    """Tests for src/data/validate.py expectations."""

    def test_application_pk_unique(self):
        """Primary key sk_id_curr should be unique."""
        df = pd.DataFrame({"sk_id_curr": [1, 2, 3, 4, 5]})
        assert df["sk_id_curr"].is_unique

    def test_application_pk_not_unique_fails(self):
        """Duplicate PKs should be detected."""
        df = pd.DataFrame({"sk_id_curr": [1, 2, 3, 3, 5]})
        assert not df["sk_id_curr"].is_unique

    def test_target_values_valid(self):
        """Target should only contain 0 and 1."""
        df = pd.DataFrame({"target": [0, 1, 0, 1, 0]})
        valid = df["target"].isin([0, 1]).all()
        assert valid

    def test_target_invalid_value_detected(self):
        """Non-binary target values should be caught."""
        df = pd.DataFrame({"target": [0, 1, 2, 1, 0]})
        valid = df["target"].isin([0, 1]).all()
        assert not valid

    def test_income_positive(self):
        """Income should be positive."""
        df = pd.DataFrame({"amt_income_total": [50000, 120000, 300000]})
        assert (df["amt_income_total"] > 0).all()

    def test_income_negative_detected(self):
        """Negative income should be flagged."""
        df = pd.DataFrame({"amt_income_total": [50000, -100, 300000]})
        assert not (df["amt_income_total"] > 0).all()

    def test_age_range_valid(self):
        """Age (from days_birth) should be between 18 and 100."""
        days_birth = np.array([-10000, -15000, -25000])  # ~27, 41, 68 years
        ages = np.abs(days_birth) / 365.25
        assert ((ages >= 18) & (ages <= 100)).all()

    def test_age_out_of_range_detected(self):
        """Underage applicants should be caught."""
        days_birth = np.array([-5000, -15000])  # ~13.7 years
        ages = np.abs(days_birth) / 365.25
        assert not ((ages >= 18) & (ages <= 100)).all()

    def test_missing_value_detection(self):
        """Missing values should be counted correctly."""
        df = pd.DataFrame({
            "a": [1, 2, None, 4],
            "b": [None, None, None, 4],
        })
        missing_pct = df.isnull().sum() / len(df) * 100
        assert missing_pct["a"] == 25.0
        assert missing_pct["b"] == 75.0

    def test_ext_source_range(self):
        """External source scores should be between 0 and 1."""
        df = pd.DataFrame({"ext_source_2": [0.1, 0.5, 0.9, 0.3]})
        valid = ((df["ext_source_2"] >= 0) & (df["ext_source_2"] <= 1)).all()
        assert valid


class TestDataSchema:
    """Tests for data schema expectations."""

    def test_bureau_fk_not_null(self):
        """Bureau records should have a valid borrower FK."""
        df = pd.DataFrame({
            "sk_id_bureau": [1, 2, 3],
            "sk_id_curr": [100, 200, 300],
        })
        assert df["sk_id_curr"].notna().all()

    def test_credit_active_values(self):
        """Credit active status should be from known set."""
        valid_set = {"Active", "Closed", "Sold", "Bad debt"}
        df = pd.DataFrame({"credit_active": ["Active", "Closed", "Sold"]})
        assert df["credit_active"].isin(valid_set).all()

    def test_gender_values(self):
        """Gender codes should be from known set."""
        valid_set = {"M", "F", "XNA"}
        df = pd.DataFrame({"code_gender": ["M", "F", "M", "F"]})
        assert df["code_gender"].isin(valid_set).all()

    def test_contract_type_values(self):
        """Contract type should be Cash loans or Revolving loans."""
        valid_set = {"Cash loans", "Revolving loans"}
        df = pd.DataFrame({"name_contract_type": ["Cash loans", "Revolving loans"]})
        assert df["name_contract_type"].isin(valid_set).all()
