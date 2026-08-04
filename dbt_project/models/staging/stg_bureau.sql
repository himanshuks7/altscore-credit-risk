/*
    Staging model: Bureau
    
    Cleans external credit history data.
    - Standardizes credit status values
    - Converts days to years
    - Removes records with invalid foreign keys
*/

WITH source AS (
    SELECT * FROM {{ source('raw', 'bureau') }}
),

cleaned AS (
    SELECT
        sk_id_bureau,
        sk_id_curr,
        
        -- Credit status
        credit_active,
        CASE 
            WHEN credit_active = 'Active' THEN TRUE
            ELSE FALSE 
        END AS is_active_credit,
        credit_type,
        credit_currency,
        
        -- Timing (convert days to years)
        ROUND(ABS(days_credit) / 365.25, 2) AS years_since_credit_opened,
        CASE 
            WHEN days_credit_enddate IS NOT NULL 
            THEN ROUND(days_credit_enddate / 365.25, 2)
            ELSE NULL 
        END AS years_to_credit_end,
        CASE 
            WHEN days_enddate_fact IS NOT NULL 
            THEN ROUND(ABS(days_enddate_fact) / 365.25, 2)
            ELSE NULL 
        END AS years_since_credit_closed,
        ROUND(ABS(days_credit_update) / 365.25, 2) AS years_since_last_update,
        
        -- Amounts
        GREATEST(amt_credit_sum, 0) AS credit_amount,
        COALESCE(amt_credit_sum_debt, 0) AS outstanding_debt,
        COALESCE(amt_credit_sum_limit, 0) AS credit_limit,
        COALESCE(amt_credit_sum_overdue, 0) AS overdue_amount,
        COALESCE(amt_credit_max_overdue, 0) AS max_overdue_amount,
        COALESCE(amt_annuity, 0) AS annuity_amount,
        
        -- Overdue flags
        credit_day_overdue,
        CASE WHEN credit_day_overdue > 0 THEN TRUE ELSE FALSE END AS has_overdue,
        cnt_credit_prolong,
        
        -- Utilization ratio (for active credits with limits)
        CASE 
            WHEN amt_credit_sum_limit > 0 AND credit_active = 'Active'
            THEN ROUND(COALESCE(amt_credit_sum_debt, 0) / amt_credit_sum_limit, 4)
            ELSE NULL 
        END AS credit_utilization_ratio

    FROM source
    WHERE sk_id_curr IS NOT NULL
      AND sk_id_bureau IS NOT NULL
)

SELECT * FROM cleaned
