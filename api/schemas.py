"""
Pydantic Schemas for the Credit Scoring API

Defines request/response models for the FastAPI endpoints.
"""

from pydantic import BaseModel, Field
from typing import Optional, List


class BorrowerInput(BaseModel):
    """Input features for a single borrower scoring request."""

    # Demographics
    age_years: float = Field(..., ge=18, le=100, description="Borrower age in years")
    gender: str = Field(..., description="Gender (M/F)")
    cnt_children: int = Field(0, ge=0, description="Number of children")
    cnt_fam_members: float = Field(1, ge=1, description="Family members count")

    # Employment
    employment_years: Optional[float] = Field(None, ge=0, description="Years of employment")
    name_income_type: str = Field("Working", description="Income type")
    occupation_type: Optional[str] = Field(None, description="Occupation type")

    # Financial
    amt_income_total: float = Field(..., gt=0, description="Total annual income")
    amt_credit: float = Field(..., gt=0, description="Credit amount requested")
    amt_annuity: Optional[float] = Field(None, ge=0, description="Loan annuity amount")
    amt_goods_price: Optional[float] = Field(None, ge=0, description="Goods price for loan")
    name_contract_type: str = Field("Cash loans", description="Contract type")

    # External scores (alternative data proxies)
    ext_source_1: Optional[float] = Field(None, ge=0, le=1)
    ext_source_2: Optional[float] = Field(None, ge=0, le=1)
    ext_source_3: Optional[float] = Field(None, ge=0, le=1)

    # Property
    owns_car: bool = Field(False, description="Owns a car")
    owns_realty: bool = Field(False, description="Owns real estate")

    # Alternative data features (from internal payment history)
    on_time_payment_rate: Optional[float] = Field(None, ge=0, le=1)
    paid_in_full_rate: Optional[float] = Field(None, ge=0, le=1)
    severe_late_payment_rate: Optional[float] = Field(None, ge=0, le=1)
    avg_days_payment_delay: Optional[float] = Field(None)

    # Bureau features (may be null for thin-file borrowers)
    total_bureau_credits: Optional[int] = Field(None, ge=0)
    bureau_overdue_rate: Optional[float] = Field(None, ge=0, le=1)
    bureau_avg_utilization: Optional[float] = Field(None, ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "age_years": 35.0,
                "gender": "M",
                "cnt_children": 1,
                "cnt_fam_members": 3,
                "employment_years": 8.5,
                "name_income_type": "Working",
                "occupation_type": "Laborers",
                "amt_income_total": 270000.0,
                "amt_credit": 675000.0,
                "amt_annuity": 35000.0,
                "amt_goods_price": 625000.0,
                "name_contract_type": "Cash loans",
                "ext_source_1": 0.5,
                "ext_source_2": 0.6,
                "ext_source_3": 0.4,
                "owns_car": True,
                "owns_realty": True,
                "on_time_payment_rate": 0.85,
                "paid_in_full_rate": 0.90,
                "severe_late_payment_rate": 0.02,
                "avg_days_payment_delay": 2.5,
                "total_bureau_credits": 5,
                "bureau_overdue_rate": 0.1,
                "bureau_avg_utilization": 0.35,
            }
        }


class RiskFactor(BaseModel):
    """A single risk factor contributing to the credit score."""
    feature: str = Field(..., description="Feature name")
    impact: str = Field(..., description="Direction: increases or decreases risk")
    shap_value: float = Field(..., description="SHAP contribution value")
    description: str = Field(..., description="Human-readable explanation")


class ScoringResponse(BaseModel):
    """Response from the credit scoring endpoint."""
    borrower_id: str = Field(..., description="Unique request ID")
    risk_score: float = Field(..., ge=0, le=1, description="Uncalibrated model score for demonstration only")
    risk_category: str = Field(..., description="Low / Medium / High / Very High")
    credit_decision: str = Field(..., description="APPROVE / REVIEW / DECLINE")
    is_thin_file: bool = Field(..., description="True if borrower has no bureau history")
    top_risk_factors: List[RiskFactor] = Field(..., description="Top 5 SHAP-based risk factors")
    model_version: str = Field(..., description="Model version used for scoring")

    class Config:
        json_schema_extra = {
            "example": {
                "borrower_id": "req-12345",
                "risk_score": 0.12,
                "risk_category": "Low",
                "credit_decision": "APPROVE",
                "is_thin_file": False,
                "top_risk_factors": [
                    {
                        "feature": "ext_source_2",
                        "impact": "decreases",
                        "shap_value": -0.15,
                        "description": "ext_source_2 = 0.6 decreases default risk",
                    }
                ],
                "model_version": "v1.0.0",
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_version: str
    features_count: int
