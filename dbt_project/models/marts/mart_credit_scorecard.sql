/*
    Mart model: Credit Scorecard
    
    Final analytics table containing the complete feature set for each applicant.
    Joins the main application data with all derived alternative data features.
    This table is directly used for ML model training and inference.
*/

{{ config(materialized='table', schema='marts') }}

WITH apps AS (
    SELECT * FROM {{ ref('stg_application') }}
),

bureau AS (
    SELECT * FROM {{ ref('int_borrower_bureau_features') }}
),

payments AS (
    SELECT * FROM {{ ref('int_borrower_payment_features') }}
),

cc AS (
    SELECT * FROM {{ ref('int_borrower_credit_card_features') }}
),

joined AS (
    SELECT
        -- Base application info
        a.sk_id_curr,
        a.target,
        a.name_contract_type,
        a.owns_car,
        a.owns_realty,
        a.gender,
        a.age_years,
        a.age_group,
        a.employment_years,
        a.occupation_type,
        a.organization_type,
        a.amt_income_total,
        a.amt_credit,
        a.amt_annuity,
        a.credit_to_income_ratio,
        a.annuity_to_income_ratio,
        a.goods_to_credit_ratio,
        a.ext_source_1,
        a.ext_source_2,
        a.ext_source_3,
        a.ext_source_sum,
        a.address_mismatch_score,
        
        -- External credit bureau history (may be null for thin-file)
        b.total_bureau_credits,
        b.active_credits_count,
        b.overall_debt_ratio,
        b.overdue_rate AS bureau_overdue_rate,
        b.max_days_overdue AS bureau_max_dpd,
        b.avg_utilization_ratio AS bureau_avg_utilization,
        
        -- Alternative Data: Internal payment history
        p.total_installments_paid,
        p.on_time_payment_rate,
        p.severe_late_payment_rate,
        p.paid_in_full_rate,
        p.avg_days_payment_delay,
        
        -- Alternative Data: Credit card behavior
        c.active_cc_months,
        c.avg_cc_utilization,
        c.min_payment_met_rate,
        c.months_with_dpd AS cc_months_with_dpd,
        c.total_atm_drawings_amount,
        
        -- Flag identifying thin-file borrowers (our core business case)
        CASE 
            WHEN b.total_bureau_credits IS NULL OR b.total_bureau_credits = 0 
            THEN TRUE 
            ELSE FALSE 
        END AS is_thin_file

    FROM apps a
    LEFT JOIN bureau b ON a.sk_id_curr = b.sk_id_curr
    LEFT JOIN payments p ON a.sk_id_curr = p.sk_id_curr
    LEFT JOIN cc c ON a.sk_id_curr = c.sk_id_curr
)

SELECT * FROM joined
