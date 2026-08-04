/*
    Staging model: Credit Card Balance
    
    Monthly credit card balance snapshots — tracks utilization behavior,
    minimum payment patterns, and drawing activity over time.
*/

WITH source AS (
    SELECT * FROM {{ source('raw', 'credit_card_balance') }}
),

cleaned AS (
    SELECT
        sk_id_curr,
        sk_id_prev,
        months_balance,
        
        -- Balance info
        COALESCE(amt_balance, 0) AS balance,
        COALESCE(amt_credit_limit_actual, 0) AS credit_limit,
        
        -- Utilization
        CASE 
            WHEN amt_credit_limit_actual > 0 
            THEN ROUND(COALESCE(amt_balance, 0) / amt_credit_limit_actual, 4)
            ELSE NULL 
        END AS utilization_ratio,
        
        -- Payment behavior
        COALESCE(amt_payment_current, 0) AS payment_current,
        COALESCE(amt_payment_total_current, 0) AS payment_total,
        COALESCE(amt_inst_min_regularity, 0) AS min_payment_required,
        
        CASE 
            WHEN amt_inst_min_regularity > 0 AND amt_payment_total_current >= amt_inst_min_regularity
            THEN TRUE
            ELSE FALSE 
        END AS met_minimum_payment,
        
        -- Drawing activity
        COALESCE(amt_drawings_atm_current, 0) AS atm_drawings,
        COALESCE(amt_drawings_current, 0) AS total_drawings,
        COALESCE(cnt_drawings_atm_current, 0) AS atm_drawing_count,
        COALESCE(cnt_drawings_current, 0) AS total_drawing_count,
        
        -- Overdue status
        COALESCE(sk_dpd, 0) AS days_past_due,
        COALESCE(sk_dpd_def, 0) AS days_past_due_defaulted,
        CASE WHEN COALESCE(sk_dpd, 0) > 0 THEN TRUE ELSE FALSE END AS is_overdue,
        
        -- Contract status
        name_contract_status AS contract_status

    FROM source
    WHERE sk_id_curr IS NOT NULL
)

SELECT * FROM cleaned
