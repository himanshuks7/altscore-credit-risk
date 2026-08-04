/*
    Staging model: Previous Application
    
    Cleans previous loan application data at Home Credit.
    Tracks whether borrowers were previously approved/rejected.
*/

WITH source AS (
    SELECT * FROM {{ source('raw', 'previous_application') }}
),

cleaned AS (
    SELECT
        sk_id_prev,
        sk_id_curr,
        
        -- Application details
        name_contract_type AS prev_contract_type,
        name_contract_status AS prev_application_status,
        CASE 
            WHEN name_contract_status = 'Approved' THEN TRUE
            ELSE FALSE 
        END AS was_approved,
        CASE 
            WHEN name_contract_status = 'Refused' THEN TRUE
            ELSE FALSE 
        END AS was_refused,
        
        -- Amounts
        amt_application AS prev_amount_applied,
        amt_credit AS prev_amount_credited,
        COALESCE(amt_down_payment, 0) AS prev_down_payment,
        amt_goods_price AS prev_goods_price,
        COALESCE(amt_annuity, 0) AS prev_annuity,
        
        -- Loan purpose & channel
        name_cash_loan_purpose AS loan_purpose,
        channel_type,
        name_seller_industry AS seller_industry,
        name_goods_category AS goods_category,
        name_product_type AS product_type,
        product_combination,
        
        -- Client type
        name_client_type AS client_type,
        
        -- Timing
        ROUND(ABS(days_decision) / 365.25, 2) AS years_since_decision,
        cnt_payment AS planned_installments,
        
        -- Yield group (interest rate tier)
        name_yield_group AS yield_group,
        
        -- Insurance
        COALESCE(nflag_insured_on_approval, 0) AS had_insurance,
        
        -- Rejection reason (for refused applications)
        code_reject_reason AS rejection_reason

    FROM source
    WHERE sk_id_curr IS NOT NULL
      AND sk_id_prev IS NOT NULL
)

SELECT * FROM cleaned
