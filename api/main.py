"""
AltScore Credit Risk Scoring API

FastAPI application that serves the trained XGBoost model
as a REST endpoint for real-time credit scoring.
"""

import uuid
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pathlib import Path
from src.features.scoring import borrower_features

from api.schemas import BorrowerInput, ScoringResponse, RiskFactor, HealthResponse

# Global model state
MODEL = None
EXPLAINER = None
MODEL_COLUMNS = None
MODEL_VERSION = "v1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global MODEL, EXPLAINER, MODEL_COLUMNS

    model_path = Path("models/xgboost_altscore.json")


    if model_path.exists():
        MODEL = xgb.Booster()
        MODEL.load_model(model_path)
        MODEL_COLUMNS = MODEL.feature_names
        if not MODEL_COLUMNS:
            raise ValueError("Model requires named features")
        EXPLAINER = shap.TreeExplainer(MODEL)
        print(f"Model loaded: {model_path}")
    else:
        print(f"WARNING: Model not found at {model_path}")

    yield

    # Cleanup
    MODEL = None
    EXPLAINER = None


app = FastAPI(
    title="AltScore Credit Risk API",
    description=(
        "Real-time credit scoring engine using alternative data. "
        "Scores thin-file borrowers who lack traditional credit history."
    ),
    version=MODEL_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def prepare_features(borrower: BorrowerInput) -> pd.DataFrame:
    """Convert a BorrowerInput into a feature vector matching the training schema.

    Args:
        borrower: Pydantic model with borrower features.

    Returns:
        Single-row DataFrame with model-compatible features.
    """
    return borrower_features(borrower, MODEL_COLUMNS)


def classify_risk(score: float) -> tuple:
    """Map a risk score to a category and decision.

    Args:
        score: Uncalibrated risk score (0 to 1).

    Returns:
        Tuple of (risk_category, credit_decision).
    """
    if score < 0.10:
        return "Low", "APPROVE"
    elif score < 0.25:
        return "Medium", "APPROVE"
    elif score < 0.50:
        return "High", "REVIEW"
    else:
        return "Very High", "DECLINE"


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and model status."""
    return HealthResponse(
        status="healthy" if MODEL else "model_not_loaded",
        model_loaded=MODEL is not None,
        model_version=MODEL_VERSION,
        features_count=len(MODEL_COLUMNS) if MODEL_COLUMNS else 0,
    )


@app.post("/score", response_model=ScoringResponse)
async def score_borrower(borrower: BorrowerInput):
    """Score a single borrower and return risk assessment with explanations.

    Accepts borrower features and returns:
    - Risk score (uncalibrated, demonstration only)
    - Risk category and credit decision
    - Top 5 SHAP-based risk factors (explainability)
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    # Prepare features
    features_df = prepare_features(borrower)
    dmatrix = xgb.DMatrix(features_df)

    # Predict
    risk_score = float(MODEL.predict(dmatrix)[0])
    risk_category, credit_decision = classify_risk(risk_score)

    # SHAP explanations
    top_factors = []
    if EXPLAINER:
        shap_values = EXPLAINER.shap_values(dmatrix)
        if isinstance(shap_values, np.ndarray):
            sv = shap_values[0]
        else:
            sv = shap_values

        feature_impacts = sorted(
            zip(features_df.columns, sv),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:5]

        for feat_name, shap_val in feature_impacts:
            direction = "increases" if shap_val > 0 else "decreases"
            feat_value = features_df[feat_name].iloc[0]
            top_factors.append(RiskFactor(
                feature=feat_name,
                impact=direction,
                shap_value=round(float(shap_val), 4),
                description=f"{feat_name} = {feat_value:.4f} {direction} default risk",
            ))

    is_thin_file = not bool(borrower.total_bureau_credits)

    return ScoringResponse(
        borrower_id=f"req-{uuid.uuid4().hex[:8]}",
        risk_score=round(risk_score, 4),
        risk_category=risk_category,
        credit_decision=credit_decision,
        is_thin_file=is_thin_file,
        top_risk_factors=top_factors,
        model_version=MODEL_VERSION,
    )


@app.post("/score/batch")
async def score_batch(borrowers: list[BorrowerInput]):
    """Score multiple borrowers in a single request.

    Args:
        borrowers: List of borrower inputs (max 100).

    Returns:
        List of scoring responses.
    """
    if len(borrowers) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 borrowers per batch request.")

    results = []
    for b in borrowers:
        result = await score_borrower(b)
        results.append(result)

    return results
