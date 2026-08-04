/*
    Staging model: POS Cash Balance
    
    Monthly point-of-sale and cash loan balance snapshots.
    Tracks payment discipline on retail/cash loans.
*/

WITH source AS (
    SELECT * FROM {{ source('raw', 'pos_cash_balance') }}
),

cleaned AS (
    SELECT
        sk_id_curr,
        sk_id_prev,
        months_balance,
        
        -- Installment tracking
        cnt_instalment AS total_installments,
        cnt_instalment_future AS remaining_installments,
        
        -- Completion ratio
        CASE 
            WHEN cnt_instalment > 0 
            THEN ROUND(1.0 - (COALESCE(cnt_instalment_future, 0)::NUMERIC / cnt_instalment), 4)
            ELSE NULL 
        END AS completion_ratio,
        
        -- Contract status
        name_contract_status AS contract_status,
        CASE 
            WHEN name_contract_status = 'Completed' THEN TRUE
            ELSE FALSE 
        END AS is_completed,
        CASE 
            WHEN name_contract_status = 'Active' THEN TRUE
            ELSE FALSE 
        END AS is_active,
        
        -- Days past due
        COALESCE(sk_dpd, 0) AS days_past_due,
        COALESCE(sk_dpd_def, 0) AS days_past_due_defaulted,
        CASE WHEN COALESCE(sk_dpd, 0) > 0 THEN TRUE ELSE FALSE END AS is_overdue

    FROM source
    WHERE sk_id_curr IS NOT NULL
)

SELECT * FROM cleaned
