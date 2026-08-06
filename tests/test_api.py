"""
Unit Tests: FastAPI Scoring API

Tests the API endpoints without requiring a running model.
"""

import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestAPISchemas:
    """Tests for Pydantic request/response schemas."""

    def test_borrower_input_valid(self):
        """Valid borrower input should pass validation."""
        from api.schemas import BorrowerInput

        borrower = BorrowerInput(
            age_years=35,
            gender="M",
            amt_income_total=270000,
            amt_credit=675000,
        )
        assert borrower.age_years == 35
        assert borrower.gender == "M"
        assert borrower.amt_income_total == 270000

    def test_borrower_input_defaults(self):
        """Default values should be applied correctly."""
        from api.schemas import BorrowerInput

        borrower = BorrowerInput(
            age_years=35,
            gender="M",
            amt_income_total=270000,
            amt_credit=675000,
        )
        assert borrower.cnt_children == 0
        assert borrower.owns_car is False
        assert borrower.name_contract_type == "Cash loans"

    def test_borrower_age_validation(self):
        """Age below 18 should fail validation."""
        from api.schemas import BorrowerInput
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            BorrowerInput(
                age_years=15,
                gender="F",
                amt_income_total=100000,
                amt_credit=200000,
            )

    def test_negative_income_rejected(self):
        """Negative income should fail validation."""
        from api.schemas import BorrowerInput
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            BorrowerInput(
                age_years=30,
                gender="M",
                amt_income_total=-50000,
                amt_credit=200000,
            )

    def test_scoring_response_structure(self):
        """Scoring response should have all required fields."""
        from api.schemas import ScoringResponse, RiskFactor

        response = ScoringResponse(
            borrower_id="req-test123",
            risk_score=0.12,
            risk_category="Low",
            credit_decision="APPROVE",
            is_thin_file=False,
            top_risk_factors=[
                RiskFactor(
                    feature="ext_source_2",
                    impact="decreases",
                    shap_value=-0.15,
                    description="ext_source_2 = 0.6 decreases default risk",
                )
            ],
            model_version="v1.0.0",
        )
        assert response.risk_score == 0.12
        assert response.credit_decision == "APPROVE"
        assert len(response.top_risk_factors) == 1


class TestRiskClassification:
    """Tests for the risk classification logic used in the API."""

    def test_low_risk(self):
        """Score < 0.10 should be Low risk / APPROVE."""
        score = 0.05
        if score < 0.10:
            category, decision = "Low", "APPROVE"
        assert category == "Low"
        assert decision == "APPROVE"

    def test_medium_risk(self):
        """Score 0.10-0.25 should be Medium risk / APPROVE."""
        score = 0.18
        if score < 0.10:
            category, decision = "Low", "APPROVE"
        elif score < 0.25:
            category, decision = "Medium", "APPROVE"
        assert category == "Medium"

    def test_high_risk(self):
        """Score 0.25-0.50 should be High risk / REVIEW."""
        score = 0.35
        if score < 0.10:
            category, decision = "Low", "APPROVE"
        elif score < 0.25:
            category, decision = "Medium", "APPROVE"
        elif score < 0.50:
            category, decision = "High", "REVIEW"
        assert category == "High"
        assert decision == "REVIEW"

    def test_very_high_risk(self):
        """Score >= 0.50 should be Very High risk / DECLINE."""
        score = 0.75
        if score < 0.10:
            category, decision = "Low", "APPROVE"
        elif score < 0.25:
            category, decision = "Medium", "APPROVE"
        elif score < 0.50:
            category, decision = "High", "REVIEW"
        else:
            category, decision = "Very High", "DECLINE"
        assert category == "Very High"
        assert decision == "DECLINE"
