/*
    Intermediate model: Borrower Bureau Features
    
    Aggregates bureau data to one row per borrower (sk_id_curr).
    Creates credit history features from external financial institutions.
*/

{{ config(materialized='table', schema='intermediate') }}

WITH bureau_agg AS (
    SELECT
        sk_id_curr,
        
        -- Credit count features
        COUNT(*) AS total_bureau_credits,
        SUM(CASE WHEN is_active_credit THEN 1 ELSE 0 END) AS active_credits_count,
        SUM(CASE WHEN NOT is_active_credit THEN 1 ELSE 0 END) AS closed_credits_count,
        COUNT(DISTINCT credit_type) AS credit_type_diversity,
        
        -- Amount features
        SUM(credit_amount) AS total_credit_amount,
        AVG(credit_amount) AS avg_credit_amount,
        MAX(credit_amount) AS max_credit_amount,
        SUM(outstanding_debt) AS total_outstanding_debt,
        SUM(overdue_amount) AS total_overdue_amount,
        MAX(max_overdue_amount) AS worst_overdue_amount,
        SUM(annuity_amount) AS total_annuity_burden,
        
        -- Debt ratio
        CASE 
            WHEN SUM(credit_amount) > 0 
            THEN ROUND(SUM(outstanding_debt) / SUM(credit_amount), 4)
            ELSE 0 
        END AS overall_debt_ratio,
        
        -- Overdue behavior
        SUM(CASE WHEN has_overdue THEN 1 ELSE 0 END) AS credits_with_overdue,
        MAX(credit_day_overdue) AS max_days_overdue,
        SUM(cnt_credit_prolong) AS total_prolongations,
        
        -- Overdue rate
        CASE 
            WHEN COUNT(*) > 0
            THEN ROUND(SUM(CASE WHEN has_overdue THEN 1 ELSE 0 END)::NUMERIC / COUNT(*), 4)
            ELSE 0 
        END AS overdue_rate,
        
        -- Credit history depth
        MAX(years_since_credit_opened) AS oldest_credit_years,
        MIN(years_since_credit_opened) AS newest_credit_years,
        AVG(years_since_credit_opened) AS avg_credit_age_years,
        
        -- Utilization (for active credits with limits)
        AVG(credit_utilization_ratio) AS avg_utilization_ratio,
        MAX(credit_utilization_ratio) AS max_utilization_ratio,
        
        -- Update recency
        MIN(years_since_last_update) AS most_recent_update_years

    FROM {{ ref('stg_bureau') }}
    GROUP BY sk_id_curr
)

SELECT * FROM bureau_agg
