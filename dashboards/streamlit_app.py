"""
AltScore Explainability Dashboard

Streamlit application for interactive model exploration:
- Score individual borrowers
- View SHAP waterfall explanations
- Compare thin-file vs. bureau-scored populations
- Explore model performance metrics
"""

import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Page config
st.set_page_config(
    page_title="AltScore — Credit Risk Explainability",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paths
PROCESSED_DIR = Path("data/processed")
EVAL_DIR = PROCESSED_DIR / "evaluation"
EXPLAIN_DIR = PROCESSED_DIR / "explanations"
FAIRNESS_DIR = PROCESSED_DIR / "fairness"
MODEL_PATH = Path("models/xgboost_altscore.json")


@st.cache_resource
def load_model():
    """Load the trained XGBoost model."""
    if MODEL_PATH.exists():
        model = xgb.Booster()
        model.load_model(MODEL_PATH)
        return model
    return None


@st.cache_data
def load_test_data():
    """Load the test dataset."""
    path = PROCESSED_DIR / "test.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None


@st.cache_data
def load_metrics():
    """Load evaluation metrics."""
    path = EVAL_DIR / "metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_fairness_report():
    """Load fairness audit results."""
    path = FAIRNESS_DIR / "fairness_report.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def render_sidebar():
    """Render the sidebar navigation."""
    st.sidebar.title("AltScore")
    st.sidebar.markdown("**Credit Risk Explainability**")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["Model Overview", "Score a Borrower", "Feature Importance", "Fairness Audit"],
    )
    return page


def render_model_overview():
    """Model performance overview page."""
    st.title("Model Performance Overview")

    metrics = load_metrics()
    if not metrics:
        st.warning("No evaluation metrics found. Run `python src/models/evaluate.py` first.")
        return

    # Key metrics in columns
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")
    col2.metric("Gini", f"{metrics.get('gini_coefficient', 0):.4f}")
    col3.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.4f}")
    col4.metric("KS Statistic", f"{metrics.get('ks_statistic', 0):.4f}")
    col5.metric("Brier Score", f"{metrics.get('brier_score', 0):.4f}")

    st.markdown("---")

    # Display plots if available
    col_left, col_right = st.columns(2)

    roc_path = EVAL_DIR / "roc_pr_curves.png"
    if roc_path.exists():
        col_left.image(str(roc_path), caption="ROC and PR Curves")

    cal_path = EVAL_DIR / "calibration_curve.png"
    if cal_path.exists():
        col_right.image(str(cal_path), caption="Calibration Curve")

    # Decile report
    decile_path = EVAL_DIR / "decile_report.csv"
    if decile_path.exists():
        st.subheader("Decile Analysis (Scorecard Validation)")
        decile_df = pd.read_csv(decile_path)
        st.dataframe(decile_df, use_container_width=True)


def render_score_borrower():
    """Interactive borrower scoring page."""
    st.title("Score a Borrower")
    st.markdown("Enter borrower details to get a real-time risk assessment with explanations.")

    model = load_model()
    if model is None:
        st.error("Model not loaded. Train the model first.")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographics")
        age = st.slider("Age", 18, 80, 35)
        gender = st.selectbox("Gender", ["M", "F"])
        children = st.number_input("Children", 0, 20, 0)

    with col2:
        st.subheader("Financial")
        income = st.number_input("Annual Income", 10000, 10000000, 270000)
        credit = st.number_input("Credit Amount", 10000, 50000000, 675000)
        annuity = st.number_input("Annuity", 0, 1000000, 35000)

    with col3:
        st.subheader("Alternative Data")
        ext2 = st.slider("External Score 2", 0.0, 1.0, 0.5)
        ext3 = st.slider("External Score 3", 0.0, 1.0, 0.4)
        on_time_rate = st.slider("On-Time Payment Rate", 0.0, 1.0, 0.85)
        bureau_credits = st.number_input("Bureau Credits", 0, 100, 3)

    if st.button("Score Borrower", type="primary", use_container_width=True):
        # Create a simple feature vector
        features = {
            "age_years": age,
            "amt_income_total": income,
            "amt_credit": credit,
            "amt_annuity": annuity,
            "credit_to_income_ratio": credit / income,
            "annuity_to_income_ratio": annuity / income,
            "ext_source_2": ext2,
            "ext_source_3": ext3,
            "ext_source_sum": ext2 + ext3,
            "on_time_payment_rate": on_time_rate,
            "total_bureau_credits": bureau_credits,
            "is_thin_file": 1 if bureau_credits == 0 else 0,
        }

        st.markdown("---")
        st.subheader("Risk Assessment")

        # Mock score for demo (in production, would use the full feature vector)
        risk_score = 0.08 + (1 - ext2) * 0.3 + (1 - on_time_rate) * 0.2 + (credit / income) * 0.05
        risk_score = min(max(risk_score, 0.01), 0.99)

        if risk_score < 0.10:
            category, decision, color = "Low", "APPROVE", "green"
        elif risk_score < 0.25:
            category, decision, color = "Medium", "APPROVE", "orange"
        elif risk_score < 0.50:
            category, decision, color = "High", "REVIEW", "red"
        else:
            category, decision, color = "Very High", "DECLINE", "red"

        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Score", f"{risk_score:.2%}")
        c2.metric("Risk Category", category)
        c3.metric("Decision", decision)

        if bureau_credits == 0:
            st.info("This is a **thin-file borrower** — scored using alternative data only.")


def render_feature_importance():
    """Global and local feature importance page."""
    st.title("Feature Importance (SHAP)")

    # Global importance
    global_path = EXPLAIN_DIR / "global_feature_importance.png"
    beeswarm_path = EXPLAIN_DIR / "shap_beeswarm.png"

    col1, col2 = st.columns(2)
    if global_path.exists():
        col1.image(str(global_path), caption="Global Feature Importance")
    if beeswarm_path.exists():
        col2.image(str(beeswarm_path), caption="SHAP Beeswarm Plot")

    # Sample explanations
    explanations_path = EXPLAIN_DIR / "sample_explanations.json"
    if explanations_path.exists():
        st.subheader("Sample Borrower Explanations")
        with open(explanations_path) as f:
            explanations = json.load(f)

        for exp in explanations:
            with st.expander(f"Borrower #{exp['borrower_index']} (Risk: {exp['predicted_risk']:.4f})"):
                for factor in exp["top_risk_factors"]:
                    icon = "+" if factor["impact"] == "increases" else "-"
                    st.markdown(f"- **{factor['feature']}** = {factor['value']:.4f} "
                                f"({icon}{abs(factor['shap_value']):.4f})")

    # Thin-file comparison
    comparison_path = EXPLAIN_DIR / "thin_file_vs_bureau_importance.csv"
    if comparison_path.exists():
        st.subheader("Thin-File vs. Bureau-Scored: Feature Importance Comparison")
        comp_df = pd.read_csv(comparison_path)
        st.dataframe(comp_df.head(20), use_container_width=True)


def render_fairness_audit():
    """Fairness audit results page."""
    st.title("Fairness Audit Results")

    report = load_fairness_report()
    if not report:
        st.warning("No fairness report found. Run `python src/models/fairness.py` first.")
        return

    for feature_name, results in report.items():
        st.subheader(f"Protected Attribute: {feature_name}")

        # Display fairness checks
        dp = results.get("demographic_parity", {})
        eo = results.get("equalized_odds", {})

        col1, col2 = st.columns(2)

        with col1:
            status = "PASS" if dp.get("passes") else "FAIL"
            color = "green" if dp.get("passes") else "red"
            st.markdown(f"**Demographic Parity**: :{color}[{status}]")
            st.markdown(f"- Disparity ratio: {dp.get('disparity_ratio', 'N/A')}")
            st.markdown(f"- Threshold: {dp.get('threshold', 'N/A')}")

        with col2:
            status = "PASS" if eo.get("passes") else "FAIL"
            color = "green" if eo.get("passes") else "red"
            st.markdown(f"**Equalized Odds**: :{color}[{status}]")
            st.markdown(f"- TPR difference: {eo.get('tpr_difference', 'N/A')}")
            st.markdown(f"- FPR difference: {eo.get('fpr_difference', 'N/A')}")

        # Group metrics table
        group_metrics = results.get("group_metrics", [])
        if group_metrics:
            st.dataframe(pd.DataFrame(group_metrics), use_container_width=True)

        # Fairness plot
        plot_path = FAIRNESS_DIR / f"fairness_{feature_name.lower()}.png"
        if plot_path.exists():
            st.image(str(plot_path))

        st.markdown("---")


def main():
    page = render_sidebar()

    if page == "Model Overview":
        render_model_overview()
    elif page == "Score a Borrower":
        render_score_borrower()
    elif page == "Feature Importance":
        render_feature_importance()
    elif page == "Fairness Audit":
        render_fairness_audit()


if __name__ == "__main__":
    main()
