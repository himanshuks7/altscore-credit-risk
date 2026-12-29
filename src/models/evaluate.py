"""
Model Evaluation Module

Evaluates the trained credit risk model on the test set.
Generates comprehensive performance metrics:
- ROC-AUC and Precision-Recall AUC
- Gini Coefficient and KS Statistic (Standard credit risk metrics)
- Calibration curves and Expected Calibration Error
- Decile analysis for scorecard validation
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, 
    average_precision_score, confusion_matrix, brier_score_loss
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import PROCESSED_DATA_DIR
from src.utils.logger import get_logger

log = get_logger(__name__)

# Style settings
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
EVAL_DIR = PROCESSED_DATA_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


def calculate_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calculate the Kolmogorov-Smirnov (KS) statistic.
    
    A standard metric in credit scoring measuring the model's ability 
    to separate "good" and "bad" borrowers.
    """
    df = pd.DataFrame({"target": y_true, "prob": y_prob})
    df = df.sort_values(by="prob", ascending=False)
    
    df["cum_bads"] = df["target"].cumsum() / df["target"].sum()
    df["cum_goods"] = (1 - df["target"]).cumsum() / (len(df) - df["target"].sum())
    
    df["ks"] = np.abs(df["cum_bads"] - df["cum_goods"])
    return df["ks"].max()


def generate_decile_report(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Generate a decile analysis report for the scorecard."""
    df = pd.DataFrame({"target": y_true, "prob": y_prob})
    
    # Sort descending by risk probability
    df = df.sort_values(by="prob", ascending=False)
    
    # Create 10 equal-sized buckets (deciles)
    df["decile"] = pd.qcut(df["prob"], q=10, labels=False, duplicates="drop")
    # Reverse so decile 1 is highest risk
    df["decile"] = df["decile"].max() - df["decile"] + 1
    
    # Aggregate metrics per decile
    decile_report = df.groupby("decile").agg(
        borrowers=("target", "count"),
        defaults=("target", "sum"),
        min_prob=("prob", "min"),
        max_prob=("prob", "max"),
        mean_prob=("prob", "mean")
    ).reset_index()
    
    decile_report["default_rate"] = decile_report["defaults"] / decile_report["borrowers"]
    
    # Cumulative metrics
    total_defaults = df["target"].sum()
    decile_report["cum_defaults"] = decile_report["defaults"].cumsum()
    decile_report["capture_rate"] = decile_report["cum_defaults"] / total_defaults
    
    return decile_report


def plot_roc_pr_curves(y_true: np.ndarray, y_prob: np.ndarray):
    """Plot ROC and Precision-Recall curves side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    axes[0].plot(fpr, tpr, color="#2ecc71", lw=2, label=f"ROC Curve (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Receiver Operating Characteristic (ROC)", fontweight="bold")
    axes[0].legend(loc="lower right")
    
    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    default_rate = y_true.mean()
    
    axes[1].plot(recall, precision, color="#e74c3c", lw=2, label=f"PR Curve (AUC = {pr_auc:.3f})")
    axes[1].axhline(y=default_rate, color="gray", linestyle="--", label=f"Baseline ({default_rate:.3f})")
    axes[1].set_xlabel("Recall (True Positive Rate)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve", fontweight="bold")
    axes[1].legend(loc="upper right")
    
    plt.tight_layout()
    fig.savefig(EVAL_DIR / "roc_pr_curves.png", dpi=150)
    plt.close()


def plot_calibration_curve(y_true: np.ndarray, y_prob: np.ndarray):
    """Plot model calibration (predicted vs actual probabilities)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_true, y_prob)
    
    ax.plot(prob_pred, prob_true, marker="o", lw=2, color="#3498db", label=f"XGBoost (Brier = {brier:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly Calibrated")
    
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (Actual Default Rate)")
    ax.set_title("Calibration Curve (Reliability Diagram)", fontweight="bold")
    ax.legend(loc="upper left")
    
    plt.tight_layout()
    fig.savefig(EVAL_DIR / "calibration_curve.png", dpi=150)
    plt.close()


def evaluate_model():
    """Main evaluation pipeline."""
    log.info("=" * 60)
    log.info("AltScore — Model Evaluation")
    log.info("=" * 60)
    
    # Load test data
    test_path = PROCESSED_DATA_DIR / "test.parquet"
    if not test_path.exists():
        log.error("Test data not found.")
        return
        
    test_df = pd.read_parquet(test_path)
    y_test = test_df.pop("target").values
    X_test = test_df
    
    # Load model
    model_path = Path("models/xgboost_altscore.json")
    if not model_path.exists():
        log.error("Model not found. Train the model first.")
        return
        
    model = xgb.Booster()
    model.load_model(model_path)
    
    # Generate predictions
    log.info("Generating predictions on test set...")
    dtest = xgb.DMatrix(X_test)
    y_prob = model.predict(dtest)
    
    # Calculate metrics
    auc = roc_auc_score(y_test, y_prob)
    gini = 2 * auc - 1
    pr_auc = average_precision_score(y_test, y_prob)
    ks_stat = calculate_ks_statistic(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    
    # Match the API's illustrative decline threshold.
    predicted_default = y_prob >= 0.50
    metrics = {
        "test_count": len(y_test),
        "accuracy_at_0_50": float(np.mean(predicted_default == y_test)),
        "always_repay_accuracy": float(np.mean(y_test == 0)),
        "default_recall_at_0_50": float(predicted_default[y_test == 1].mean()),
        "roc_auc": float(auc),
        "gini_coefficient": float(gini),
        "pr_auc": float(pr_auc),
        "ks_statistic": float(ks_stat),
        "brier_score": float(brier)
    }
    
    log.info("\nPerformance Metrics:")
    log.info(f"  ROC-AUC:          {auc:.4f}")
    log.info(f"  Gini Coefficient: {gini:.4f}")
    log.info(f"  PR-AUC:           {pr_auc:.4f}")
    log.info(f"  KS Statistic:     {ks_stat:.4f} (Ideal: > 0.4)")
    log.info(f"  Brier Score:      {brier:.4f}")
    
    # Generate plots
    log.info("\nGenerating evaluation plots...")
    plot_roc_pr_curves(y_test, y_prob)
    plot_calibration_curve(y_test, y_prob)
    
    # Decile report
    decile_df = generate_decile_report(y_test, y_prob)
    decile_df.to_csv(EVAL_DIR / "decile_report.csv", index=False)
    
    log.info("\nTop 3 Risk Deciles (Scorecard Validation):")
    top_3 = decile_df.head(3)
    for _, row in top_3.iterrows():
        log.info(f"  Decile {int(row['decile'])}: {row['default_rate']:.1%} default rate "
                 f"(Captures {row['capture_rate']:.1%} of all defaults)")
    
    # Save metrics
    with open(EVAL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    log.info(f"\nEvaluation reports saved to {EVAL_DIR}")
    log.info("Evaluation complete ✅")


if __name__ == "__main__":
    evaluate_model()
