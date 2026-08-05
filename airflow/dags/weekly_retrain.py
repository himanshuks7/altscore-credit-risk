"""
Airflow DAG: Weekly Model Retraining

Orchestrates the weekly model retraining pipeline:
1. Feature engineering (load latest mart data)
2. Train XGBoost model with Optuna hyperparameter tuning
3. Evaluate model on holdout test set
4. Run SHAP explainability analysis
5. Run fairness audit
6. Register model in MLflow if performance improves
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "altscore",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

dag = DAG(
    dag_id="weekly_model_retrain",
    default_args=default_args,
    description="Retrain credit scoring model with latest data, evaluate, and audit",
    schedule_interval="0 6 * * 0",  # 6 AM every Sunday
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml", "training", "altscore"],
)


def run_feature_engineering():
    """Prepare training data from the latest mart."""
    from src.features.engineer import prepare_training_data
    prepare_training_data()


def run_model_training():
    """Train XGBoost with Optuna tuning."""
    from src.models.train import run_training_pipeline
    run_training_pipeline(tune_hyperparameters=True)


def run_evaluation():
    """Evaluate model and check performance thresholds."""
    from src.models.evaluate import evaluate_model
    evaluate_model()


def run_explainability():
    """Generate SHAP explanations."""
    from src.models.explain import run_explainability
    run_explainability()


def run_fairness_audit():
    """Run fairness checks on the new model."""
    from src.models.fairness import run_fairness_audit
    run_fairness_audit()


def check_model_quality(**context):
    """Gate: only promote model if it passes quality checks.

    Reads the evaluation metrics and fairness results to decide
    whether to register the model in MLflow or trigger an alert.
    """
    import json
    from pathlib import Path

    metrics_path = Path("data/processed/evaluation/metrics.json")
    fairness_path = Path("data/processed/fairness/fairness_report.json")

    # Check AUC threshold
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
        auc = metrics.get("roc_auc", 0)
        if auc < 0.75:
            print(f"Model AUC ({auc:.4f}) below threshold (0.75). Skipping promotion.")
            return "alert_model_degradation"

    # Check fairness
    if fairness_path.exists():
        with open(fairness_path) as f:
            fairness = json.load(f)
        for feature, results in fairness.items():
            dp = results.get("demographic_parity", {})
            if not dp.get("passes", True):
                print(f"Model fails demographic parity for {feature}. Skipping promotion.")
                return "alert_model_degradation"

    return "register_model"


def register_model():
    """Register the model in MLflow model registry."""
    import mlflow

    mlflow.set_tracking_uri("http://localhost:5000")
    client = mlflow.tracking.MlflowClient()

    # Get the latest run
    experiment = client.get_experiment_by_name("AltScore_Credit_Risk")
    if experiment:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.roc_auc DESC"],
            max_results=1,
        )
        if runs:
            best_run = runs[0]
            model_uri = f"runs:/{best_run.info.run_id}/model"
            mlflow.register_model(model_uri, "AltScore_CreditRisk")
            print(f"Model registered from run {best_run.info.run_id}")


def alert_degradation():
    """Send alert about model performance degradation."""
    print("ALERT: Model quality check failed. Review required before deployment.")


# Task definitions
t_features = PythonOperator(
    task_id="feature_engineering",
    python_callable=run_feature_engineering,
    dag=dag,
)

t_train = PythonOperator(
    task_id="train_model",
    python_callable=run_model_training,
    dag=dag,
)

t_evaluate = PythonOperator(
    task_id="evaluate_model",
    python_callable=run_evaluation,
    dag=dag,
)

t_explain = PythonOperator(
    task_id="shap_explainability",
    python_callable=run_explainability,
    dag=dag,
)

t_fairness = PythonOperator(
    task_id="fairness_audit",
    python_callable=run_fairness_audit,
    dag=dag,
)

t_quality_gate = BranchPythonOperator(
    task_id="model_quality_gate",
    python_callable=check_model_quality,
    dag=dag,
)

t_register = PythonOperator(
    task_id="register_model",
    python_callable=register_model,
    dag=dag,
)

t_alert = PythonOperator(
    task_id="alert_model_degradation",
    python_callable=alert_degradation,
    dag=dag,
)

# Pipeline
t_features >> t_train >> t_evaluate >> [t_explain, t_fairness] >> t_quality_gate
t_quality_gate >> [t_register, t_alert]
