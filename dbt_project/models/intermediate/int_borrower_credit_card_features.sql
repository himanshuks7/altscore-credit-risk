/*
    Intermediate model: Borrower Credit Card Features
    
    Aggregates monthly credit card balance snapshots to one row per borrower.
    Extracts alternative data features based on credit card usage.
*/

{{ config(materialized='table', schema='intermediate') }}

WITH cc_balance AS (
    SELECT * FROM {{ ref('stg_credit_card') }}
),

cc_agg AS (
    SELECT
        sk_id_curr,
        
        -- Monthly activity volume
        COUNT(DISTINCT months_balance) AS active_cc_months,
        
        -- Utilization behavior
        AVG(utilization_ratio) AS avg_cc_utilization,
        MAX(utilization_ratio) AS max_cc_utilization,
        
        -- Payment discipline
        SUM(CASE WHEN met_minimum_payment THEN 1 ELSE 0 END) AS min_payment_met_count,
        CASE 
            WHEN COUNT(DISTINCT months_balance) > 0 
            THEN ROUND(SUM(CASE WHEN met_minimum_payment THEN 1 ELSE 0 END)::NUMERIC / COUNT(DISTINCT months_balance), 4)
            ELSE 0 
        END AS min_payment_met_rate,
        
        -- Overdue behavior
        SUM(CASE WHEN is_overdue THEN 1 ELSE 0 END) AS months_with_dpd,
        MAX(days_past_due) AS max_cc_dpd,
        
        -- Drawing behavior (liquidity needs)
        SUM(atm_drawings) AS total_atm_drawings_amount,
        SUM(total_drawings) AS total_drawings_amount,
        AVG(total_drawing_count) AS avg_drawings_per_month

    FROM cc_balance
    GROUP BY sk_id_curr
)

SELECT * FROM cc_agg
