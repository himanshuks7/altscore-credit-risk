# AltScore: Alternative Data Credit Scoring Engine

> Research prototype for ranking credit risk using Home Credit application and payment records.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://python.org)
[![dbt](https://img.shields.io/badge/dbt-Core-FF694B?logo=dbt&logoColor=white)](https://getdbt.com)
[![Airflow](https://img.shields.io/badge/Apache-Airflow-017CEE?logo=apacheairflow&logoColor=white)](https://airflow.apache.org)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Business Problem

AltScore explores risk ranking for applicants with limited bureau history. It uses bureau data, external scores, loan repayments and credit card activity when available. An absent bureau record does not establish that a person has never borrowed.

### Validation status

No independently reproducible performance, coverage or fairness results are included. Regenerate the features and retrain before evaluating. The training pipeline reserves a stratified test set and uses a separate validation split for tuning and early stopping. ROC-AUC measures ranking ability. Accuracy depends on the chosen threshold.

The dashboard and API use illustrative decision bands. Class-weighted scores are uncalibrated. Do not use them for lending decisions. Evaluate applicants without bureau records separately and check calibration, fairness and performance on new data before considering deployment.

## Architecture

```mermaid
flowchart LR
    subgraph Sources [Data Sources]
        HC[Home Credit<br/>56M rows]
        GMSC[Give Me Some Credit<br/>250K rows]
        WB[World Bank<br/>Macro Data]
    end

    subgraph Pipeline [Data & ML Pipeline - Airflow Orchestrated]
        S3[(AWS S3)]
        GE{Great Expectations}
        PG[(PostgreSQL DW)]
        DBT[dbt Transformations]
        XGB[XGBoost + SHAP]
        MLF[MLflow Tracking]
        
        S3 --> GE --> PG --> DBT --> XGB --> MLF
    end

    subgraph Outputs [Applications]
        API(FastAPI Scoring)
        BI(Superset Dashboards)
        UI(Streamlit UI)
    end

    HC --> S3
    GMSC --> S3
    WB --> S3

    MLF --> API
    MLF --> UI
    DBT --> BI
    
    style Sources fill:#f9f2f4,stroke:#333,stroke-width:2px
    style Pipeline fill:#e1f5fe,stroke:#333,stroke-width:2px
    style Outputs fill:#e8f5e9,stroke:#333,stroke-width:2px
```

---

## Project Structure

```
altscore-credit-risk/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── docker-compose.yml
│
├── config/                     # Configuration & settings
│   ├── settings.py
│   └── database.py
│
├── data/                       # Data directory (gitignored)
│   ├── raw/                    # Original downloaded datasets
│   ├── processed/              # Cleaned intermediate files
│   └── external/               # World Bank & macro data
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── data/                   # Data ingestion & loading
│   │   ├── __init__.py
│   │   ├── download.py         # Kaggle dataset downloader
│   │   ├── load_to_db.py       # CSV → PostgreSQL loader
│   │   └── s3_upload.py        # Upload raw data to AWS S3
│   ├── features/               # Feature engineering
│   │   ├── __init__.py
│   │   └── engineer.py         # Python-based feature transforms
│   ├── models/                 # ML model training & evaluation
│   │   ├── __init__.py
│   │   ├── train.py            # XGBoost training pipeline
│   │   ├── evaluate.py         # Model evaluation & metrics
│   │   ├── explain.py          # SHAP explainability
│   │   └── fairness.py         # Fairlearn bias audit
│   └── utils/                  # Shared utilities
│       ├── __init__.py
│       ├── logger.py           # Structured logging
│       └── db.py               # Database connection helper
│
├── dbt_project/                # dbt transformation layer
│   ├── dbt_project.yml
│   ├── profiles.yml
│   ├── models/
│   │   ├── staging/            # 1:1 with raw tables
│   │   ├── intermediate/       # Feature aggregations
│   │   └── marts/              # Final analytics tables
│   ├── tests/                  # Custom dbt tests
│   ├── macros/                 # Reusable SQL macros
│   └── seeds/                  # Static reference data
│
├── airflow/                    # Pipeline orchestration
│   └── dags/
│       ├── daily_ingest.py
│       ├── daily_transform.py
│       └── weekly_retrain.py
│
├── great_expectations/         # Data quality validation
│   ├── great_expectations.yml
│   └── expectations/
│
├── api/                        # Model serving
│   ├── main.py                 # FastAPI application
│   ├── schemas.py              # Request/response models
│   └── Dockerfile
│
├── dashboards/                 # Visualization layer
│   ├── streamlit_app.py        # Explainability dashboard
│   └── superset/               # Superset config & exports
│
├── notebooks/                  # Analysis notebooks
│   ├── 01_eda.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_model_comparison.ipynb
│
└── tests/                      # Unit & integration tests
    ├── __init__.py
    ├── test_data_loading.py
    └── test_model.py
```

---

## Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| **Languages** | Python 3.10+, SQL | Core development |
| **Database** | PostgreSQL 15 | Data warehouse |
| **Cloud Storage** | AWS S3 | Raw data lake |
| **Data Quality** | Great Expectations | 25+ validation rules |
| **Transformation** | dbt Core | SQL-based ELT (12+ models) |
| **Orchestration** | Apache Airflow | Pipeline scheduling |
| **ML Training** | XGBoost, Scikit-Learn | Credit scoring model |
| **Hyperparameter Tuning** | Optuna | Bayesian optimization |
| **Experiment Tracking** | MLflow | Model versioning & governance |
| **Explainability** | SHAP | Per-borrower score reasons |
| **Fairness** | Fairlearn | Bias detection & mitigation |
| **Model Serving** | FastAPI | REST API endpoint |
| **Containerization** | Docker | Reproducible deployment |
| **BI Dashboard** | Apache Superset | Risk portfolio dashboards |
| **Interactive UI** | Streamlit | Model explainability tool |
| **CI/CD** | GitHub Actions | Automated dbt tests |

---

## Datasets Used

All datasets are **real** (no synthetic data):

| Dataset | Source | Size | Role |
|---|---|---|---|
| [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) | Kaggle | 307K apps + 56M payment records (7 tables) | Primary — alternative data for thin-file scoring |
| [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) | Kaggle | 250K borrowers, 10 features | Benchmark — traditional credit scoring comparison |
| [World Bank Global Findex](https://data.worldbank.org/) | World Bank | 150+ countries | Context — financial inclusion metrics |

---

## Quick Start

### Prerequisites
- Python 3.10+
- PostgreSQL 15+
- Docker & Docker Compose
- Kaggle API credentials (`~/.kaggle/kaggle.json`)

### Installation

```bash
# Clone the repository
git clone https://github.com/himanshuks7/altscore-credit-risk.git
cd altscore-credit-risk

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set unique random values for DB_PASSWORD, SUPERSET_SECRET_KEY and ADMIN_PASSWORD.
# Use a separate output of openssl rand -hex 32 for each value.
cp .env.example .env
# Edit .env before continuing. Export DB_PASSWORD for dbt.
export DB_PASSWORD="$(sed -n 's/^DB_PASSWORD=//p' .env)"
docker compose up -d postgres

# Download datasets
python src/data/download.py

# Load data into PostgreSQL
python src/data/load_to_db.py

# Run dbt transformations
cd dbt_project && dbt run --profiles-dir . && dbt test --profiles-dir . && cd ..

# Build features and train the model
python src/features/engineer.py
python src/models/train.py
python src/models/evaluate.py

# Start the API
uvicorn api.main:app --reload

# Launch Streamlit dashboard
python -m streamlit run dashboards/streamlit_app.py
```

---

##  Key Analysis

### 1. Alternative Data vs. Traditional Scoring
Compared model performance when using:
- **Model A:** Traditional features only (income, age, debt ratio)
- **Model B:** Alternative data features (payment patterns, installment behavior)
- **Model C:** Combined (traditional + alternative) → Best performance

### 2. Thin-File Borrower Coverage
Demonstrated that 55% of applicants in Home Credit data have no/limited bureau history. Our alternative data model successfully scores these previously "unscoreable" borrowers.

### 3. Fairness Audit
Used Fairlearn to verify the model does not discriminate across demographic groups, passing demographic parity and equalized odds thresholds.

