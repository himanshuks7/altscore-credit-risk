"""
SHAP Explainability Module

Generates per-borrower explanations for credit risk predictions:
- Global feature importance (which features matter most overall)
- Local explanations (why THIS borrower got THIS score)
- Thin-file vs. bureau-scored comparison
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from pathlib import Path
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import PROCESSED_DATA_DIR
from src.utils.logger import get_logger

log = get_logger(__name__)

EXPLAIN_DIR = PROCESSED_DATA_DIR / "explanations"
EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)


def load_model_and_data():
    """Load trained model and test data."""
    model_path = Path("models/xgboost_altscore.json")
    test_path = PROCESSED_DATA_DIR / "test.parquet"

    if not model_path.exists() or not test_path.exists():
        log.error("Model or test data not found. Run train.py first.")
        raise FileNotFoundError("Missing model or data files.")

    model = xgb.Booster()
    model.load_model(model_path)

    test_df = pd.read_parquet(test_path)
    y_test = test_df.pop("target")
    X_test = test_df

    return model, X_test, y_test


def compute_shap_values(model, X: pd.DataFrame) -> shap.Explanation:
    """Compute SHAP values using TreeExplainer.

    Args:
        model: Trained XGBoost Booster.
        X: Feature matrix.

    Returns:
        SHAP Explanation object.
    """
    log.info(f"Computing SHAP values for {len(X):,} samples...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(xgb.DMatrix(X))

    log.info("SHAP values computed.")
    return shap_values


def plot_global_importance(shap_values, X: pd.DataFrame):
    """Generate global feature importance plots."""
    log.info("Generating global feature importance plot...")

    # Summary bar plot (top 20 features)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.bar(shap_values, max_display=20, show=False)
    plt.title("Global Feature Importance (Mean |SHAP|)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EXPLAIN_DIR / "global_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Beeswarm plot (shows direction of impact)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, max_display=20, show=False)
    plt.title("Feature Impact Direction (SHAP Beeswarm)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EXPLAIN_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    log.info("Global plots saved.")


def generate_borrower_explanation(
    shap_values,
    X: pd.DataFrame,
    borrower_index: int,
    top_n: int = 5,
) -> dict:
    """Generate a human-readable explanation for a single borrower.

    Args:
        shap_values: SHAP Explanation object.
        X: Feature matrix.
        borrower_index: Row index of the borrower.
        top_n: Number of top contributing features to include.

    Returns:
        Dictionary with the borrower's explanation.
    """
    sv = shap_values[borrower_index]

    # Get top features by absolute SHAP value
    feature_impacts = pd.DataFrame({
        "feature": X.columns,
        "shap_value": sv.values,
        "feature_value": X.iloc[borrower_index].values,
    })
    feature_impacts["abs_shap"] = feature_impacts["shap_value"].abs()
    top_features = feature_impacts.nlargest(top_n, "abs_shap")

    reasons = []
    for _, row in top_features.iterrows():
        direction = "increases" if row["shap_value"] > 0 else "decreases"
        reasons.append({
            "feature": row["feature"],
            "value": float(row["feature_value"]),
            "shap_value": float(row["shap_value"]),
            "impact": direction,
            "description": f"{row['feature']} = {row['feature_value']:.4f} {direction} default risk",
        })

    explanation = {
        "borrower_index": borrower_index,
        "base_value": float(sv.base_values),
        "predicted_risk": float(sv.base_values + sv.values.sum()),
        "top_risk_factors": reasons,
    }

    return explanation


def plot_borrower_waterfall(shap_values, borrower_index: int):
    """Generate a waterfall plot for a single borrower."""
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(shap_values[borrower_index], max_display=10, show=False)
    plt.title(f"Borrower #{borrower_index} — Risk Score Breakdown", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EXPLAIN_DIR / f"waterfall_borrower_{borrower_index}.png", dpi=150, bbox_inches="tight")
    plt.close()


def compare_thin_file_importance(shap_values, X: pd.DataFrame):
    """Compare feature importance: thin-file vs. bureau-scored borrowers."""
    if "is_thin_file" not in X.columns:
        log.warning("is_thin_file column not found. Skipping comparison.")
        return

    thin_mask = X["is_thin_file"].eq(1).to_numpy()
    bureau_mask = ~thin_mask

    log.info(f"Thin-file borrowers: {thin_mask.sum():,}")
    log.info(f"Bureau-scored borrowers: {bureau_mask.sum():,}")

    # Mean absolute SHAP values per group
    thin_importance = pd.DataFrame({
        "feature": X.columns,
        "thin_file_importance": np.abs(shap_values.values[thin_mask]).mean(axis=0),
        "bureau_importance": np.abs(shap_values.values[bureau_mask]).mean(axis=0),
    })
    thin_importance["importance_diff"] = (
        thin_importance["thin_file_importance"] - thin_importance["bureau_importance"]
    )
    thin_importance = thin_importance.sort_values("importance_diff", ascending=False)

    # Save report
    thin_importance.to_csv(EXPLAIN_DIR / "thin_file_vs_bureau_importance.csv", index=False)

    log.info("\nTop features MORE important for thin-file borrowers:")
    for _, row in thin_importance.head(5).iterrows():
        log.info(f"  {row['feature']}: +{row['importance_diff']:.4f}")

    log.info("\nTop features MORE important for bureau-scored borrowers:")
    for _, row in thin_importance.tail(5).iterrows():
        log.info(f"  {row['feature']}: {row['importance_diff']:.4f}")


def run_explainability():
    """Full explainability pipeline."""
    log.info("=" * 60)
    log.info("AltScore — SHAP Explainability Pipeline")
    log.info("=" * 60)

    model, X_test, y_test = load_model_and_data()
    shap_values = compute_shap_values(model, X_test)

    # 1. Global importance
    plot_global_importance(shap_values, X_test)

    # 2. Sample borrower explanations
    log.info("\nGenerating sample borrower explanations...")
    sample_explanations = []
    for idx in [0, 1, 2]:
        explanation = generate_borrower_explanation(shap_values, X_test, idx)
        sample_explanations.append(explanation)
        plot_borrower_waterfall(shap_values, idx)

        log.info(f"\nBorrower #{idx}:")
        log.info(f"  Predicted risk: {explanation['predicted_risk']:.4f}")
        for reason in explanation["top_risk_factors"]:
            log.info(f"  - {reason['description']}")

    # Save sample explanations
    with open(EXPLAIN_DIR / "sample_explanations.json", "w") as f:
        json.dump(sample_explanations, f, indent=2)

    # 3. Thin-file vs bureau comparison
    compare_thin_file_importance(shap_values, X_test)

    log.info("\nExplainability pipeline complete.")


if __name__ == "__main__":
    run_explainability()
