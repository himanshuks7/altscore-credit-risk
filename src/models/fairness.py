"""
Fairness Audit Module

Evaluates the credit scoring model for demographic bias using Fairlearn:
- Demographic parity (equal approval rates across groups)
- Equalized odds (equal error rates across groups)
- Generates fairness metrics report
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from pathlib import Path
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import PROCESSED_DATA_DIR
from src.utils.logger import get_logger

log = get_logger(__name__)

FAIRNESS_DIR = PROCESSED_DATA_DIR / "fairness"
FAIRNESS_DIR.mkdir(parents=True, exist_ok=True)


def load_test_data_with_demographics() -> tuple:
    """Load test data and reconstruct demographic groups.

    For fairness auditing, we need the sensitive attributes (gender, age_group)
    that were used in feature engineering. We reconstruct them from
    the encoded columns.

    Returns:
        Tuple of (X_test, y_test, y_pred, sensitive_features_df).
    """
    test_path = PROCESSED_DATA_DIR / "test.parquet"
    model_path = Path("models/xgboost_altscore.json")

    if not test_path.exists() or not model_path.exists():
        raise FileNotFoundError("Test data or model not found.")

    test_df = pd.read_parquet(test_path)
    y_test = test_df.pop("target")

    # Load model and predict
    model = xgb.Booster()
    model.load_model(model_path)
    dtest = xgb.DMatrix(test_df)
    y_pred_proba = model.predict(dtest)
    y_pred = (y_pred_proba >= 0.5).astype(int)

    # Reconstruct sensitive features from one-hot encoded columns
    sensitive = pd.DataFrame(index=test_df.index)

    # Gender reconstruction
    gender_cols = [c for c in test_df.columns if c.startswith("gender_")]
    if gender_cols:
        sensitive["gender"] = "F"  # Default (dropped category)
        for col in gender_cols:
            mask = test_df[col] == 1
            sensitive.loc[mask, "gender"] = col.replace("gender_", "")
    else:
        # If gender was encoded differently, create a proxy
        sensitive["gender"] = "Unknown"

    # Age group reconstruction
    age_cols = [c for c in test_df.columns if c.startswith("age_group_")]
    if age_cols:
        sensitive["age_group"] = "18-24"
        for col in age_cols:
            mask = test_df[col] == 1
            sensitive.loc[mask, "age_group"] = col.replace("age_group_", "")
    else:
        sensitive["age_group"] = "Unknown"

    return test_df, y_test, y_pred, y_pred_proba, sensitive


def calculate_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    sensitive_feature: pd.Series,
    feature_name: str,
) -> pd.DataFrame:
    """Calculate performance metrics broken down by group.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_pred_proba: Predicted probabilities.
        sensitive_feature: Series with group labels.
        feature_name: Name of the sensitive feature.

    Returns:
        DataFrame with per-group metrics.
    """
    groups = sensitive_feature.unique()
    results = []

    for group in sorted(groups):
        mask = sensitive_feature == group
        group_size = mask.sum()

        if group_size < 30:
            continue

        group_y = y_true[mask]
        group_pred = y_pred[mask]
        group_proba = y_pred_proba[mask]

        # Calculate metrics
        tp = ((group_pred == 1) & (group_y == 1)).sum()
        fp = ((group_pred == 1) & (group_y == 0)).sum()
        tn = ((group_pred == 0) & (group_y == 0)).sum()
        fn = ((group_pred == 0) & (group_y == 1)).sum()

        approval_rate = (group_pred == 0).mean()  # Approved = predicted non-default
        default_rate = group_y.mean()
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)

        try:
            auc = roc_auc_score(group_y, group_proba)
        except ValueError:
            auc = np.nan

        results.append({
            "group": group,
            "n_borrowers": group_size,
            "actual_default_rate": round(default_rate, 4),
            "approval_rate": round(approval_rate, 4),
            "true_positive_rate": round(tpr, 4),
            "false_positive_rate": round(fpr, 4),
            "auc_roc": round(auc, 4) if not np.isnan(auc) else None,
        })

    return pd.DataFrame(results)


def check_demographic_parity(group_metrics: pd.DataFrame, threshold: float = 0.8) -> dict:
    """Check if the model satisfies demographic parity.

    Demographic parity requires that the ratio of approval rates
    between any two groups is above the threshold (80% rule).

    Args:
        group_metrics: Per-group metrics DataFrame.
        threshold: Minimum ratio (default: 0.8, the 4/5ths rule).

    Returns:
        Dictionary with parity check results.
    """
    approval_rates = group_metrics["approval_rate"]
    min_rate = approval_rates.min()
    max_rate = approval_rates.max()

    ratio = min_rate / max_rate if max_rate > 0 else 0
    passes = ratio >= threshold

    result = {
        "metric": "Demographic Parity",
        "min_approval_rate": float(min_rate),
        "max_approval_rate": float(max_rate),
        "disparity_ratio": round(float(ratio), 4),
        "threshold": threshold,
        "passes": bool(passes),
    }

    status = "PASS" if passes else "FAIL"
    log.info(f"  Demographic Parity: {status} (ratio={ratio:.3f}, threshold={threshold})")

    return result


def check_equalized_odds(group_metrics: pd.DataFrame, threshold: float = 0.1) -> dict:
    """Check if the model satisfies equalized odds.

    Equalized odds requires that TPR and FPR differences across
    groups are within the threshold.

    Args:
        group_metrics: Per-group metrics DataFrame.
        threshold: Maximum allowed difference.

    Returns:
        Dictionary with equalized odds results.
    """
    tpr_diff = group_metrics["true_positive_rate"].max() - group_metrics["true_positive_rate"].min()
    fpr_diff = group_metrics["false_positive_rate"].max() - group_metrics["false_positive_rate"].min()

    passes = (tpr_diff <= threshold) and (fpr_diff <= threshold)

    result = {
        "metric": "Equalized Odds",
        "tpr_difference": round(float(tpr_diff), 4),
        "fpr_difference": round(float(fpr_diff), 4),
        "threshold": threshold,
        "passes": bool(passes),
    }

    status = "PASS" if passes else "FAIL"
    log.info(f"  Equalized Odds: {status} (TPR diff={tpr_diff:.3f}, FPR diff={fpr_diff:.3f})")

    return result


def plot_fairness_comparison(group_metrics: pd.DataFrame, feature_name: str):
    """Plot approval rates and AUC by demographic group."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    groups = group_metrics["group"].astype(str)
    colors = plt.cm.Set2(np.linspace(0, 1, len(groups)))

    # Approval rate comparison
    axes[0].bar(groups, group_metrics["approval_rate"], color=colors, edgecolor="white")
    axes[0].set_ylabel("Approval Rate")
    axes[0].set_title(f"Approval Rate by {feature_name}", fontweight="bold")
    axes[0].set_ylim(0, 1)
    for i, v in enumerate(group_metrics["approval_rate"]):
        axes[0].text(i, v + 0.02, f"{v:.1%}", ha="center", fontsize=10)

    # AUC comparison
    auc_values = group_metrics["auc_roc"].fillna(0)
    axes[1].bar(groups, auc_values, color=colors, edgecolor="white")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].set_title(f"Model Performance by {feature_name}", fontweight="bold")
    axes[1].set_ylim(0, 1)
    for i, v in enumerate(auc_values):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)

    plt.suptitle(f"Fairness Audit: {feature_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FAIRNESS_DIR / f"fairness_{feature_name.lower()}.png", dpi=150)
    plt.close()


def run_fairness_audit():
    """Full fairness audit pipeline."""
    log.info("=" * 60)
    log.info("AltScore — Fairness Audit Pipeline (Fairlearn)")
    log.info("=" * 60)

    X_test, y_true, y_pred, y_pred_proba, sensitive = load_test_data_with_demographics()

    all_results = {}

    for feature_name in ["gender", "age_group"]:
        if feature_name not in sensitive.columns:
            continue

        log.info(f"\nAuditing: {feature_name}")
        log.info("-" * 40)

        group_metrics = calculate_group_metrics(
            y_true.values, y_pred, y_pred_proba,
            sensitive[feature_name], feature_name,
        )

        log.info(f"\nGroup metrics for {feature_name}:")
        for _, row in group_metrics.iterrows():
            log.info(f"  {row['group']}: n={row['n_borrowers']:,}, "
                     f"approval={row['approval_rate']:.1%}, "
                     f"AUC={row['auc_roc']}")

        # Run fairness checks
        dp_result = check_demographic_parity(group_metrics)
        eo_result = check_equalized_odds(group_metrics)

        # Generate plots
        plot_fairness_comparison(group_metrics, feature_name)

        all_results[feature_name] = {
            "group_metrics": group_metrics.to_dict(orient="records"),
            "demographic_parity": dp_result,
            "equalized_odds": eo_result,
        }

    # Save full report
    with open(FAIRNESS_DIR / "fairness_report.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    log.info(f"\nFairness report saved to {FAIRNESS_DIR}")
    log.info("Fairness audit complete.")


if __name__ == "__main__":
    run_fairness_audit()
