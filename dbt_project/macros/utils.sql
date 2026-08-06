/*
    Macro: safe_divide

    Prevents division by zero errors in SQL calculations.
    Returns NULL when denominator is zero.
*/

{% macro safe_divide(numerator, denominator, precision=4) %}
    CASE
        WHEN {{ denominator }} IS NOT NULL AND {{ denominator }} != 0
        THEN ROUND(({{ numerator }})::NUMERIC / ({{ denominator }})::NUMERIC, {{ precision }})
        ELSE NULL
    END
{% endmacro %}


/*
    Macro: days_to_years

    Converts Home Credit's DAYS_ columns (negative integers
    representing days before application) to positive years.
*/

{% macro days_to_years(column, precision=2) %}
    ROUND(ABS({{ column }}) / 365.25, {{ precision }})
{% endmacro %}


/*
    Macro: flag_to_bool

    Converts Y/N flag columns to PostgreSQL boolean.
*/

{% macro flag_to_bool(column) %}
    CASE
        WHEN {{ column }} = 'Y' THEN TRUE
        WHEN {{ column }} = 'N' THEN FALSE
        ELSE NULL
    END
{% endmacro %}


/*
    Macro: classify_risk_band

    Maps a probability score to a risk band label.
    Used in mart models for dashboard reporting.
*/

{% macro classify_risk_band(score_column) %}
    CASE
        WHEN {{ score_column }} < 0.10 THEN 'Low Risk'
        WHEN {{ score_column }} < 0.25 THEN 'Medium Risk'
        WHEN {{ score_column }} < 0.50 THEN 'High Risk'
        ELSE 'Very High Risk'
    END
{% endmacro %}
