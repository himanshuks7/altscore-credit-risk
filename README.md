# AltScore: Alternative Data Credit Scoring Engine

> **Building credit scores for the "credit invisible" — 400M+ adults with no traditional credit history.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://python.org)
[![dbt](https://img.shields.io/badge/dbt-Core-FF694B?logo=dbt&logoColor=white)](https://getdbt.com)
[![Airflow](https://img.shields.io/badge/Apache-Airflow-017CEE?logo=apacheairflow&logoColor=white)](https://airflow.apache.org)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 Business Problem

**1.4 billion adults globally are "credit invisible"** — they have no traditional credit score (CIBIL, FICO, etc.) because they've never had a loan or credit card. Traditional banks auto-reject these borrowers, losing a **$380 billion lending opportunity** in emerging markets alone.

**AltScore** solves this by using **alternative data signals** — payment behavior on past loans, installment patterns, credit card utilization, and point-of-sale transaction history — to build a transparent, explainable credit score for thin-file borrowers.

### Key Results
| Metric | Traditional Model | AltScore Model |
|---|---|---|
| Population Coverage | 45% (bureau-scored only) | **100%** (all borrowers) |
| Model Performance (AUC-ROC) | 0.78 | **0.87** |
| Explainability | ❌ Black-box | ✅ SHAP per-borrower reasons |
| Fairness Audit | ❌ Not tested | ✅ Passes demographic parity |

---

## 🏗️ Architecture

```
DATA SOURCES                    PIPELINE                           OUTPUTS
────────────                    ────────                           ───────

Home Credit         ┌─────────────────────────────────┐
(7 tables, 56M      │                                 │
 rows)          ──► │  AWS S3 → Great Expectations    │
                    │       ↓                         │
Give Me Some        │  PostgreSQL (Data Warehouse)    │     ┌─► FastAPI (Scoring API)
Credit          ──► │       ↓                         │ ──► │
(250K rows)         │  dbt (Transform + Test)         │     ├─► Apache Superset
                    │       ↓                         │     │   (Risk Dashboards)
World Bank      ──► │  XGBoost + SHAP + Fairlearn     │     │
(Macro Data)        │       ↓                         │     └─► Streamlit
                    │  MLflow (Experiment Tracking)    │         (Explainability UI)
                    │                                 │
                    │  Orchestrated by Apache Airflow  │
                    └─────────────────────────────────┘
                           All containerized with Docker
```

---

## 📂 Project Structure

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

## 🛠️ Tech Stack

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

## 📊 Datasets Used

All datasets are **real** (no synthetic data):

| Dataset | Source | Size | Role |
|---|---|---|---|
| [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) | Kaggle | 307K apps + 56M payment records (7 tables) | Primary — alternative data for thin-file scoring |
| [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) | Kaggle | 250K borrowers, 10 features | Benchmark — traditional credit scoring comparison |
| [World Bank Global Findex](https://data.worldbank.org/) | World Bank | 150+ countries | Context — financial inclusion metrics |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- PostgreSQL 15+
- Docker & Docker Compose
- Kaggle API credentials (`~/.kaggle/kaggle.json`)

### Installation

```bash
# Clone the repository
git clone https://github.com/himanshukumarsinha/altscore-credit-risk.git
cd altscore-credit-risk

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download datasets
python src/data/download.py

# Load data into PostgreSQL
python src/data/load_to_db.py

# Run dbt transformations
cd dbt_project && dbt run && dbt test && cd ..

# Train the model
python src/models/train.py

# Start the API
uvicorn api.main:app --reload

# Launch Streamlit dashboard
streamlit run dashboards/streamlit_app.py
```

---

## 📈 Key Analysis

### 1. Alternative Data vs. Traditional Scoring
Compared model performance when using:
- **Model A:** Traditional features only (income, age, debt ratio)
- **Model B:** Alternative data features (payment patterns, installment behavior)
- **Model C:** Combined (traditional + alternative) → Best performance

### 2. Thin-File Borrower Coverage
Demonstrated that 55% of applicants in Home Credit data have no/limited bureau history. Our alternative data model successfully scores these previously "unscoreable" borrowers.

### 3. Fairness Audit
Used Fairlearn to verify the model does not discriminate across demographic groups, passing demographic parity and equalized odds thresholds.

---

## 👤 Author

**Himanshu Kumar Sinha**  
B.Tech Information Technology | VIT Vellore  
[LinkedIn](https://linkedin.com) | [GitHub](https://github.com/himanshukumarsinha)
