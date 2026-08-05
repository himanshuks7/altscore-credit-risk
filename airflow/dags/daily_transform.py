"""
Airflow DAG: Daily dbt Transformations

Orchestrates the dbt transformation pipeline:
1. Run dbt models (staging → intermediate → marts)
2. Run dbt tests to validate transformations
3. Generate dbt documentation
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "altscore",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 1,
    "retry_delay": timedelta(minutes=3),
}

dag = DAG(
    dag_id="daily_dbt_transform",
    default_args=default_args,
    description="Run dbt transformations: staging, intermediate, marts + tests",
    schedule_interval="0 3 * * *",  # 3 AM daily (after ingestion at 2 AM)
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["dbt", "transform", "altscore"],
)

DBT_DIR = "/opt/airflow/dbt_project"
DBT_PROFILES = "/opt/airflow/dbt_project"

# Run staging models first
t_staging = BashOperator(
    task_id="dbt_run_staging",
    bash_command=f"cd {DBT_DIR} && dbt run --select staging --profiles-dir {DBT_PROFILES}",
    dag=dag,
)

# Run intermediate models
t_intermediate = BashOperator(
    task_id="dbt_run_intermediate",
    bash_command=f"cd {DBT_DIR} && dbt run --select intermediate --profiles-dir {DBT_PROFILES}",
    dag=dag,
)

# Run mart models
t_marts = BashOperator(
    task_id="dbt_run_marts",
    bash_command=f"cd {DBT_DIR} && dbt run --select marts --profiles-dir {DBT_PROFILES}",
    dag=dag,
)

# Run dbt tests
t_test = BashOperator(
    task_id="dbt_test",
    bash_command=f"cd {DBT_DIR} && dbt test --profiles-dir {DBT_PROFILES}",
    dag=dag,
)

# Generate docs
t_docs = BashOperator(
    task_id="dbt_docs_generate",
    bash_command=f"cd {DBT_DIR} && dbt docs generate --profiles-dir {DBT_PROFILES}",
    dag=dag,
)

# Pipeline: staging → intermediate → marts → test → docs
t_staging >> t_intermediate >> t_marts >> t_test >> t_docs
