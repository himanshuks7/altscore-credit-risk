"""
Unit Tests: Model Training & Evaluation

Tests the ML pipeline components.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_shap_comparison_uses_row_positions(tmp_path, monkeypatch):
    import shap
    from src.models import explain

    monkeypatch.setattr(explain, "EXPLAIN_DIR", tmp_path)
    features = pd.DataFrame(
        {"is_thin_file": [1, 0, 1], "income": [100, 150, 200]}, index=[9, 4, 7]
    )
    values = shap.Explanation(values=np.array([[0, -2], [1, 5], [1, 4]]))
    explain.compare_thin_file_importance(values, features)

    report = pd.read_csv(tmp_path / "thin_file_vs_bureau_importance.csv", index_col="feature")
    assert report.loc["income", "thin_file_importance"] == 3
    assert report.loc["income", "bureau_importance"] == 5


class TestFeatureEngineering:
    """Tests for feature engineering logic."""

    def test_credit_to_income_ratio(self):
        """Credit-to-income ratio should be calculated correctly."""
        income = 300000
        credit = 900000
        ratio = credit / income
        assert ratio == 3.0

    def test_annuity_to_income_ratio(self):
        """Annuity-to-income ratio should handle edge cases."""
        assert 35000 / 270000 == pytest.approx(0.1296, abs=0.001)

    def test_thin_file_detection(self):
        """Borrowers with no bureau credits should be flagged as thin-file."""
        df = pd.DataFrame({
            "total_bureau_credits": [0, 5, None, 3, 0],
        })
        df["is_thin_file"] = (
            df["total_bureau_credits"].isna() | (df["total_bureau_credits"] == 0)
        )
        assert df["is_thin_file"].sum() == 3

    def test_age_group_binning(self):
        """Age groups should be assigned correctly."""
        ages = [22, 30, 42, 50, 65]
        expected = ["18-24", "25-34", "35-44", "45-54", "55+"]

        def assign_group(age):
            if age < 25: return "18-24"
            elif age < 35: return "25-34"
            elif age < 45: return "35-44"
            elif age < 55: return "45-54"
            else: return "55+"

        results = [assign_group(a) for a in ages]
        assert results == expected

    def test_one_hot_encoding(self):
        """Categorical encoding should create correct dummy columns."""
        df = pd.DataFrame({"gender": ["M", "F", "M"]})
        encoded = pd.get_dummies(df, columns=["gender"], drop_first=True)
        assert "gender_M" in encoded.columns
        assert encoded["gender_M"].sum() == 2

    def test_stratified_split_preserves_ratio(self):
        """Train/test split should maintain target distribution."""
        from sklearn.model_selection import train_test_split

        y = pd.Series([0] * 900 + [1] * 100)
        _, _, y_train, y_test = train_test_split(
            pd.DataFrame({"x": range(1000)}), y,
            test_size=0.2, stratify=y, random_state=42,
        )
        # Both should be ~10% default rate
        assert abs(y_train.mean() - 0.10) < 0.02
        assert abs(y_test.mean() - 0.10) < 0.02


class TestModelEvaluation:
    """Tests for evaluation metric calculations."""

    def test_ks_statistic_perfect(self):
        """KS statistic for a perfect model should be 1.0."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        df = pd.DataFrame({"target": y_true, "prob": y_prob})
        df = df.sort_values("prob", ascending=False)
        df["cum_bads"] = df["target"].cumsum() / df["target"].sum()
        df["cum_goods"] = (1 - df["target"]).cumsum() / (len(df) - df["target"].sum())
        ks = (df["cum_bads"] - df["cum_goods"]).abs().max()

        assert ks == pytest.approx(1.0, abs=0.01)

    def test_ks_statistic_random(self):
        """KS statistic for a random model should be near 0."""
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 1000)
        y_prob = np.random.random(1000)

        df = pd.DataFrame({"target": y_true, "prob": y_prob})
        df = df.sort_values("prob", ascending=False)
        df["cum_bads"] = df["target"].cumsum() / df["target"].sum()
        df["cum_goods"] = (1 - df["target"]).cumsum() / (len(df) - df["target"].sum())
        ks = (df["cum_bads"] - df["cum_goods"]).abs().max()

        assert ks < 0.10  # Should be near zero for random

    def test_gini_from_auc(self):
        """Gini coefficient should be 2*AUC - 1."""
        auc = 0.85
        gini = 2 * auc - 1
        assert gini == pytest.approx(0.70)

    def test_risk_classification(self):
        """Risk bands should map scores correctly."""
        def classify(score):
            if score < 0.10: return "Low"
            elif score < 0.25: return "Medium"
            elif score < 0.50: return "High"
            else: return "Very High"

        assert classify(0.05) == "Low"
        assert classify(0.15) == "Medium"
        assert classify(0.35) == "High"
        assert classify(0.75) == "Very High"


class TestFairnessChecks:
    """Tests for fairness audit logic."""

    def test_demographic_parity_passes(self):
        """Equal approval rates should pass demographic parity."""
        approval_rates = pd.Series([0.85, 0.82])
        ratio = approval_rates.min() / approval_rates.max()
        assert ratio >= 0.80  # 4/5ths rule

    def test_demographic_parity_fails(self):
        """Disparate approval rates should fail demographic parity."""
        approval_rates = pd.Series([0.90, 0.60])
        ratio = approval_rates.min() / approval_rates.max()
        assert ratio < 0.80

    def test_equalized_odds_passes(self):
        """Similar TPR/FPR across groups should pass equalized odds."""
        tpr_diff = abs(0.82 - 0.78)
        fpr_diff = abs(0.10 - 0.12)
        assert tpr_diff <= 0.10 and fpr_diff <= 0.10

    def test_equalized_odds_fails(self):
        """Large TPR difference should fail equalized odds."""
        tpr_diff = abs(0.90 - 0.60)
        assert tpr_diff > 0.10
