"""
Airflow DAG: Daily Data Ingestion

Orchestrates the daily data ingestion pipeline:
1. Download new data files (if available)
2. Validate data quality with Great Expectations
3. Load validated data into PostgreSQL
4. Upload raw files to S3 for backup
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "altscore",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

dag = DAG(
    dag_id="daily_data_ingestion",
    default_args=default_args,
    description="Download, validate, and load credit risk data into the warehouse",
    schedule_interval="0 2 * * *",  # 2 AM daily
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["data", "ingestion", "altscore"],
)


def run_download():
    """Download datasets from Kaggle."""
    from src.data.download import download_all_datasets
    download_all_datasets()


def run_validation():
    """Run Great Expectations validation on raw data."""
    from src.data.validate import run_all_validations
    results = run_all_validations()

    # Fail the task if critical validations fail
    for table, result in results.items():
        if result.get("failed", 0) > 0:
            raise ValueError(
                f"Data quality validation FAILED for {table}: "
                f"{result['failed']} critical rule(s) broken."
            )


def run_load_to_db():
    """Load validated data into PostgreSQL."""
    from src.data.load_to_db import load_all_datasets
    load_all_datasets()


def run_s3_upload():
    """Upload raw data to S3 for backup."""
    from src.data.s3_upload import upload_all_datasets
    upload_all_datasets()


# Task definitions
t_download = PythonOperator(
    task_id="download_datasets",
    python_callable=run_download,
    dag=dag,
)

t_validate = PythonOperator(
    task_id="validate_data_quality",
    python_callable=run_validation,
    dag=dag,
)

t_load = PythonOperator(
    task_id="load_to_postgres",
    python_callable=run_load_to_db,
    dag=dag,
)

t_s3_backup = PythonOperator(
    task_id="backup_to_s3",
    python_callable=run_s3_upload,
    dag=dag,
)

# Pipeline: download → validate → [load + s3_backup]
t_download >> t_validate >> [t_load, t_s3_backup]
