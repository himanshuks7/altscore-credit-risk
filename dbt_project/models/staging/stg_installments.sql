/*
    Staging model: Installments Payments
    
    Cleans repayment history data. This is key "alternative data" —
    shows actual payment behavior (on-time, late, early, missed).
*/

WITH source AS (
    SELECT * FROM {{ source('raw', 'installments_payments') }}
),

cleaned AS (
    SELECT
        sk_id_curr,
        sk_id_prev,
        num_instalment_number AS installment_number,
        num_instalment_version AS installment_version,
        
        -- Timing
        days_instalment,
        days_entry_payment,
        
        -- Payment amounts
        amt_instalment AS amount_due,
        amt_payment AS amount_paid,
        
        -- Derived payment behavior signals
        CASE 
            WHEN amt_payment >= amt_instalment THEN TRUE
            ELSE FALSE 
        END AS paid_in_full,
        
        amt_payment - amt_instalment AS payment_difference,
        
        CASE 
            WHEN days_entry_payment IS NOT NULL AND days_instalment IS NOT NULL
            THEN days_entry_payment - days_instalment
            ELSE NULL 
        END AS days_payment_delay,
        
        CASE
            WHEN days_entry_payment - days_instalment < -5 THEN 'early'
            WHEN days_entry_payment - days_instalment BETWEEN -5 AND 5 THEN 'on_time'
            WHEN days_entry_payment - days_instalment BETWEEN 6 AND 30 THEN 'slightly_late'
            WHEN days_entry_payment - days_instalment > 30 THEN 'severely_late'
            ELSE 'unknown'
        END AS payment_timeliness

    FROM source
    WHERE sk_id_curr IS NOT NULL
)

SELECT * FROM cleaned
