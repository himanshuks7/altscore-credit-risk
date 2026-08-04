"""
Database Schema Creation

Creates PostgreSQL schemas and tables for the AltScore data warehouse.
Follows a layered architecture: raw → staging → marts
"""

from sqlalchemy import text
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.db import get_engine, create_schema
from src.utils.logger import get_logger

log = get_logger(__name__)


# SQL DDL for the raw schema tables
RAW_SCHEMA_DDL = """
-- ============================================================
-- RAW SCHEMA: Mirror of source CSV files (no transformations)
-- ============================================================

CREATE TABLE IF NOT EXISTS raw.application_train (
    sk_id_curr              INTEGER PRIMARY KEY,
    target                  SMALLINT,
    name_contract_type      VARCHAR(50),
    code_gender             VARCHAR(10),
    flag_own_car            VARCHAR(5),
    flag_own_realty          VARCHAR(5),
    cnt_children            INTEGER,
    amt_income_total        NUMERIC(15,2),
    amt_credit              NUMERIC(15,2),
    amt_annuity             NUMERIC(15,2),
    amt_goods_price         NUMERIC(15,2),
    name_type_suite         VARCHAR(50),
    name_income_type        VARCHAR(50),
    name_education_type     VARCHAR(50),
    name_family_status      VARCHAR(50),
    name_housing_type       VARCHAR(50),
    region_population_relative NUMERIC(10,6),
    days_birth              INTEGER,
    days_employed           INTEGER,
    days_registration       NUMERIC(12,1),
    days_id_publish         INTEGER,
    own_car_age             NUMERIC(10,2),
    flag_mobil              SMALLINT,
    flag_emp_phone          SMALLINT,
    flag_work_phone         SMALLINT,
    flag_cont_mobile        SMALLINT,
    flag_phone              SMALLINT,
    flag_email              SMALLINT,
    occupation_type         VARCHAR(50),
    cnt_fam_members         NUMERIC(5,1),
    region_rating_client    SMALLINT,
    region_rating_client_w_city SMALLINT,
    weekday_appr_process_start VARCHAR(20),
    hour_appr_process_start INTEGER,
    reg_region_not_live_region SMALLINT,
    reg_region_not_work_region SMALLINT,
    live_region_not_work_region SMALLINT,
    reg_city_not_live_city  SMALLINT,
    reg_city_not_work_city  SMALLINT,
    live_city_not_work_city SMALLINT,
    organization_type       VARCHAR(100),
    ext_source_1            NUMERIC(15,6),
    ext_source_2            NUMERIC(15,6),
    ext_source_3            NUMERIC(15,6),
    def_30_cnt_social_circle NUMERIC(5,1),
    def_60_cnt_social_circle NUMERIC(5,1),
    days_last_phone_change  NUMERIC(12,1),
    amt_req_credit_bureau_hour NUMERIC(5,1),
    amt_req_credit_bureau_day NUMERIC(5,1),
    amt_req_credit_bureau_week NUMERIC(5,1),
    amt_req_credit_bureau_mon NUMERIC(5,1),
    amt_req_credit_bureau_qrt NUMERIC(5,1),
    amt_req_credit_bureau_year NUMERIC(5,1)
    -- Note: Additional FLAG_ and other columns loaded dynamically
);

CREATE TABLE IF NOT EXISTS raw.bureau (
    sk_id_curr              INTEGER,
    sk_id_bureau            INTEGER PRIMARY KEY,
    credit_active           VARCHAR(50),
    credit_currency         VARCHAR(50),
    days_credit             INTEGER,
    credit_day_overdue      INTEGER,
    days_credit_enddate     NUMERIC(12,1),
    days_enddate_fact       NUMERIC(12,1),
    amt_credit_max_overdue  NUMERIC(15,2),
    cnt_credit_prolong      INTEGER,
    amt_credit_sum          NUMERIC(15,2),
    amt_credit_sum_debt     NUMERIC(15,2),
    amt_credit_sum_limit    NUMERIC(15,2),
    amt_credit_sum_overdue  NUMERIC(15,2),
    credit_type             VARCHAR(50),
    days_credit_update      INTEGER,
    amt_annuity             NUMERIC(15,2)
);

CREATE TABLE IF NOT EXISTS raw.bureau_balance (
    sk_id_bureau            INTEGER,
    months_balance          INTEGER,
    status                  VARCHAR(5)
);

CREATE TABLE IF NOT EXISTS raw.previous_application (
    sk_id_prev              INTEGER PRIMARY KEY,
    sk_id_curr              INTEGER,
    name_contract_type      VARCHAR(50),
    amt_annuity             NUMERIC(15,2),
    amt_application         NUMERIC(15,2),
    amt_credit              NUMERIC(15,2),
    amt_down_payment        NUMERIC(15,2),
    amt_goods_price         NUMERIC(15,2),
    weekday_appr_process_start VARCHAR(20),
    hour_appr_process_start INTEGER,
    flag_last_appl_per_contract VARCHAR(5),
    ndays_approval          INTEGER,
    name_cash_loan_purpose  VARCHAR(50),
    name_contract_status    VARCHAR(50),
    days_decision           INTEGER,
    name_payment_type       VARCHAR(50),
    code_reject_reason      VARCHAR(50),
    name_type_suite         VARCHAR(50),
    name_client_type        VARCHAR(50),
    name_goods_category     VARCHAR(100),
    name_portfolio          VARCHAR(50),
    name_product_type       VARCHAR(50),
    channel_type            VARCHAR(50),
    sellerplace_area        INTEGER,
    name_seller_industry    VARCHAR(50),
    cnt_payment             NUMERIC(10,1),
    name_yield_group        VARCHAR(50),
    product_combination     VARCHAR(100),
    days_first_drawing      NUMERIC(12,1),
    days_first_due          NUMERIC(12,1),
    days_last_due_1st_version NUMERIC(12,1),
    days_last_due           NUMERIC(12,1),
    days_termination        NUMERIC(12,1),
    nflag_insured_on_approval NUMERIC(5,1)
);

-- ============================================================
-- BENCHMARK SCHEMA: Give Me Some Credit dataset
-- ============================================================

CREATE TABLE IF NOT EXISTS benchmark.give_me_credit (
    id                                      INTEGER PRIMARY KEY,
    serious_dlqin2yrs                       SMALLINT,
    revolving_utilization_of_unsecured_lines NUMERIC(15,6),
    age                                     INTEGER,
    number_of_time30_59days_past_due_not_worse INTEGER,
    debt_ratio                              NUMERIC(15,6),
    monthly_income                          NUMERIC(15,2),
    number_of_open_credit_lines_and_loans   INTEGER,
    number_of_times90_days_late             INTEGER,
    number_real_estate_loans_or_lines       INTEGER,
    number_of_time60_89days_past_due_not_worse INTEGER,
    number_of_dependents                    NUMERIC(5,1)
);
"""

# Index creation for performance
INDEXES_DDL = """
-- Indexes for query performance
CREATE INDEX IF NOT EXISTS idx_bureau_curr ON raw.bureau(sk_id_curr);
CREATE INDEX IF NOT EXISTS idx_bureau_balance_bureau ON raw.bureau_balance(sk_id_bureau);
CREATE INDEX IF NOT EXISTS idx_prev_app_curr ON raw.previous_application(sk_id_curr);
CREATE INDEX IF NOT EXISTS idx_app_target ON raw.application_train(target);
"""


def create_all_schemas():
    """Create all database schemas."""
    schemas = ["raw", "staging", "intermediate", "marts", "benchmark"]
    for schema in schemas:
        create_schema(schema)
    log.info(f"Created {len(schemas)} schemas: {', '.join(schemas)}")


def execute_ddl(ddl: str, description: str = ""):
    """Execute a DDL statement.
    
    Args:
        ddl: SQL DDL string to execute.
        description: Human-readable description of what's being created.
    """
    engine = get_engine()
    with engine.connect() as conn:
        for statement in ddl.split(";"):
            statement = statement.strip()
            if statement and not statement.startswith("--"):
                try:
                    conn.execute(text(statement))
                except Exception as e:
                    log.warning(f"DDL statement skipped: {e}")
        conn.commit()
    
    if description:
        log.info(f"DDL executed: {description}")


def setup_database():
    """Full database setup: schemas + tables + indexes."""
    log.info("=" * 60)
    log.info("AltScore — Database Schema Setup")
    log.info("=" * 60)
    
    # 1. Create schemas
    create_all_schemas()
    
    # 2. Create raw tables (DDL is used as reference; 
    #    actual tables are created by pandas to_sql with dynamic schema)
    log.info("Raw table DDL prepared (tables created dynamically during data load)")
    
    # 3. Create indexes
    log.info("Note: Indexes will be created after data loading for performance")
    
    log.info("\nDatabase setup complete ✅")


if __name__ == "__main__":
    setup_database()
