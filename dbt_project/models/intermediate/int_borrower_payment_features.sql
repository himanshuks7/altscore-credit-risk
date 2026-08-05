/*
    Intermediate model: Borrower Payment Features
    
    Aggregates installment payment history to one row per borrower (sk_id_curr).
    Extracts alternative data features based on actual payment behavior.
*/

{{ config(materialized='table', schema='intermediate') }}

WITH payments AS (
    SELECT * FROM {{ ref('stg_installments') }}
),

payment_agg AS (
    SELECT
        sk_id_curr,
        
        -- Volume metrics
        COUNT(*) AS total_installments_paid,
        SUM(amount_due) AS total_amount_due,
        SUM(amount_paid) AS total_amount_paid,
        
        -- Timeliness metrics
        SUM(CASE WHEN payment_timeliness = 'early' THEN 1 ELSE 0 END) AS early_payments_count,
        SUM(CASE WHEN payment_timeliness = 'on_time' THEN 1 ELSE 0 END) AS on_time_payments_count,
        SUM(CASE WHEN payment_timeliness = 'slightly_late' THEN 1 ELSE 0 END) AS slightly_late_payments_count,
        SUM(CASE WHEN payment_timeliness = 'severely_late' THEN 1 ELSE 0 END) AS severely_late_payments_count,
        
        -- Rates
        CASE 
            WHEN COUNT(*) > 0 
            THEN ROUND(SUM(CASE WHEN payment_timeliness IN ('early', 'on_time') THEN 1 ELSE 0 END)::NUMERIC / COUNT(*), 4)
            ELSE 0 
        END AS on_time_payment_rate,
        
        CASE 
            WHEN COUNT(*) > 0 
            THEN ROUND(SUM(CASE WHEN payment_timeliness = 'severely_late' THEN 1 ELSE 0 END)::NUMERIC / COUNT(*), 4)
            ELSE 0 
        END AS severe_late_payment_rate,
        
        -- Amount metrics
        SUM(CASE WHEN paid_in_full THEN 1 ELSE 0 END) AS paid_in_full_count,
        CASE 
            WHEN COUNT(*) > 0 
            THEN ROUND(SUM(CASE WHEN paid_in_full THEN 1 ELSE 0 END)::NUMERIC / COUNT(*), 4)
            ELSE 0 
        END AS paid_in_full_rate,
        
        SUM(payment_difference) AS total_payment_shortfall,
        AVG(days_payment_delay) AS avg_days_payment_delay,
        MAX(days_payment_delay) AS max_days_payment_delay

    FROM payments
    GROUP BY sk_id_curr
)

SELECT * FROM payment_agg
