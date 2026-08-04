/*
    Staging model: Application Train
    
    Cleans and standardizes the main application table.
    - Converts DAYS columns to meaningful date/age values
    - Standardizes gender codes
    - Removes impossible values
    - Adds derived columns for downstream analysis
*/

WITH source AS (
    SELECT * FROM {{ source('raw', 'application_train') }}
),

cleaned AS (
    SELECT
        sk_id_curr,
        target,
        
        -- Contract info
        name_contract_type,
        CASE 
            WHEN flag_own_car = 'Y' THEN TRUE 
            ELSE FALSE 
        END AS owns_car,
        CASE 
            WHEN flag_own_realty = 'Y' THEN TRUE 
            ELSE FALSE 
        END AS owns_realty,
        
        -- Demographics (convert DAYS to human-readable)
        CASE 
            WHEN code_gender = 'XNA' THEN NULL
            ELSE code_gender 
        END AS gender,
        cnt_children,
        ROUND(ABS(days_birth) / 365.25, 1) AS age_years,
        CASE
            WHEN ABS(days_birth) / 365.25 < 25 THEN '18-24'
            WHEN ABS(days_birth) / 365.25 < 35 THEN '25-34'
            WHEN ABS(days_birth) / 365.25 < 45 THEN '35-44'
            WHEN ABS(days_birth) / 365.25 < 55 THEN '45-54'
            ELSE '55+'
        END AS age_group,
        cnt_fam_members,
        
        -- Employment
        name_income_type,
        CASE 
            WHEN days_employed = 365243 THEN NULL  -- Known sentinel value for unemployed/retired
            ELSE ROUND(ABS(days_employed) / 365.25, 1)
        END AS employment_years,
        occupation_type,
        organization_type,
        
        -- Education & Housing
        name_education_type,
        name_family_status,
        name_housing_type,
        
        -- Financial amounts
        amt_income_total,
        amt_credit,
        amt_annuity,
        amt_goods_price,
        
        -- Derived financial ratios
        CASE 
            WHEN amt_income_total > 0 
            THEN ROUND(amt_credit / amt_income_total, 4)
            ELSE NULL 
        END AS credit_to_income_ratio,
        CASE 
            WHEN amt_income_total > 0 
            THEN ROUND(amt_annuity / amt_income_total, 4)
            ELSE NULL 
        END AS annuity_to_income_ratio,
        CASE 
            WHEN amt_credit > 0 
            THEN ROUND(amt_goods_price / amt_credit, 4)
            ELSE NULL 
        END AS goods_to_credit_ratio,
        
        -- External scores (alternative data proxies)
        ext_source_1,
        ext_source_2,
        ext_source_3,
        COALESCE(ext_source_1, 0) + COALESCE(ext_source_2, 0) + COALESCE(ext_source_3, 0) AS ext_source_sum,
        
        -- Region info
        region_population_relative,
        region_rating_client,
        region_rating_client_w_city,
        
        -- Contact flags
        flag_mobil,
        flag_emp_phone,
        flag_work_phone,
        flag_cont_mobile,
        flag_phone,
        flag_email,
        (COALESCE(flag_mobil, 0) + COALESCE(flag_emp_phone, 0) + 
         COALESCE(flag_work_phone, 0) + COALESCE(flag_phone, 0) + 
         COALESCE(flag_email, 0)) AS contact_channels_count,
        
        -- Document flags (social proof)
        COALESCE(def_30_cnt_social_circle, 0) AS defaults_30d_social_circle,
        COALESCE(def_60_cnt_social_circle, 0) AS defaults_60d_social_circle,
        
        -- Credit bureau inquiries
        COALESCE(amt_req_credit_bureau_hour, 0) AS bureau_inquiries_hour,
        COALESCE(amt_req_credit_bureau_day, 0) AS bureau_inquiries_day,
        COALESCE(amt_req_credit_bureau_week, 0) AS bureau_inquiries_week,
        COALESCE(amt_req_credit_bureau_mon, 0) AS bureau_inquiries_month,
        COALESCE(amt_req_credit_bureau_qrt, 0) AS bureau_inquiries_quarter,
        COALESCE(amt_req_credit_bureau_year, 0) AS bureau_inquiries_year,
        
        -- Timing
        weekday_appr_process_start,
        hour_appr_process_start,
        
        -- Address mismatch flags
        reg_region_not_live_region,
        reg_region_not_work_region,
        live_region_not_work_region,
        reg_city_not_live_city,
        reg_city_not_work_city,
        live_city_not_work_city,
        (COALESCE(reg_region_not_live_region, 0) + COALESCE(reg_region_not_work_region, 0) +
         COALESCE(live_region_not_work_region, 0) + COALESCE(reg_city_not_live_city, 0) +
         COALESCE(reg_city_not_work_city, 0) + COALESCE(live_city_not_work_city, 0)) AS address_mismatch_score,
        
        ABS(days_last_phone_change) / 365.25 AS years_since_phone_change

    FROM source
    WHERE 
        sk_id_curr IS NOT NULL
        AND amt_income_total > 0  -- Remove impossible income values
        AND ABS(days_birth) / 365.25 BETWEEN 18 AND 100  -- Valid age range
)

SELECT * FROM cleaned
