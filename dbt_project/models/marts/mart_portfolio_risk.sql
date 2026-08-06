/*
    Mart model: Portfolio Risk Summary
    
    Aggregated view for risk management dashboards.
    Groups borrowers by risk dimensions for portfolio-level monitoring.
    Designed to be consumed by Apache Superset dashboards.
*/

{{ config(materialized='table', schema='marts') }}

WITH scorecard AS (
    SELECT * FROM {{ ref('mart_credit_scorecard') }}
),

portfolio AS (
    SELECT
        -- Risk segmentation
        age_group,
        name_contract_type,
        CASE 
            WHEN is_thin_file THEN 'Thin-File'
            ELSE 'Bureau-Scored'
        END AS borrower_segment,
        
        -- Volume metrics
        COUNT(*) AS total_borrowers,
        SUM(CASE WHEN target = 1 THEN 1 ELSE 0 END) AS total_defaults,
        ROUND(AVG(target)::NUMERIC, 4) AS default_rate,
        
        -- Financial exposure
        SUM(amt_credit) AS total_credit_exposure,
        AVG(amt_credit) AS avg_loan_size,
        AVG(amt_income_total) AS avg_income,
        AVG(credit_to_income_ratio) AS avg_credit_to_income,
        
        -- Alternative data quality
        AVG(on_time_payment_rate) AS avg_on_time_payment_rate,
        AVG(paid_in_full_rate) AS avg_paid_in_full_rate,
        
        -- External score averages
        AVG(ext_source_1) AS avg_ext_source_1,
        AVG(ext_source_2) AS avg_ext_source_2,
        AVG(ext_source_3) AS avg_ext_source_3,
        
        -- Bureau availability
        SUM(CASE WHEN is_thin_file THEN 1 ELSE 0 END) AS thin_file_count,
        ROUND(
            SUM(CASE WHEN is_thin_file THEN 1 ELSE 0 END)::NUMERIC / COUNT(*)
        , 4) AS thin_file_ratio

    FROM scorecard
    GROUP BY age_group, name_contract_type,
        CASE WHEN is_thin_file THEN 'Thin-File' ELSE 'Bureau-Scored' END
)

SELECT * FROM portfolio
