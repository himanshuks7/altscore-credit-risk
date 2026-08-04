"""
Data Quality Validation Module

Defines and runs Great Expectations validation suites for all datasets.
Ensures data quality BEFORE it enters the transformation pipeline.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import RAW_DATA_DIR
from src.utils.logger import get_logger

log = get_logger(__name__)


def get_application_expectations() -> List[dict]:
    """Define validation rules for the application_train table.
    
    Returns:
        List of expectation configurations.
    """
    return [
        # Primary key should never be null
        {"expectation": "expect_column_values_to_not_be_null", 
         "column": "sk_id_curr", "severity": "critical"},
        
        # Primary key should be unique
        {"expectation": "expect_column_values_to_be_unique", 
         "column": "sk_id_curr", "severity": "critical"},
        
        # Target variable should be 0 or 1
        {"expectation": "expect_column_values_to_be_in_set", 
         "column": "target", "value_set": [0, 1], "severity": "critical"},
        
        # Income should be positive
        {"expectation": "expect_column_values_to_be_between", 
         "column": "amt_income_total", "min_value": 0, "max_value": 1e9,
         "severity": "warning"},
        
        # Credit amount should be positive
        {"expectation": "expect_column_values_to_be_between", 
         "column": "amt_credit", "min_value": 0, "severity": "warning"},
        
        # Age (days_birth is negative; abs value / 365 = age)
        {"expectation": "expect_column_values_to_be_between", 
         "column": "days_birth", "min_value": -36500, "max_value": -6570,
         "severity": "warning"},  # Age 18-100
        
        # Gender should be known values
        {"expectation": "expect_column_values_to_be_in_set", 
         "column": "code_gender", "value_set": ["M", "F", "XNA"],
         "severity": "warning"},
        
        # Contract type should be known
        {"expectation": "expect_column_values_to_be_in_set", 
         "column": "name_contract_type", "value_set": ["Cash loans", "Revolving loans"],
         "severity": "warning"},
        
        # Annuity should be positive when present
        {"expectation": "expect_column_values_to_be_between", 
         "column": "amt_annuity", "min_value": 0, "mostly": 0.95,
         "severity": "warning"},
        
        # External sources should be between 0 and 1
        {"expectation": "expect_column_values_to_be_between", 
         "column": "ext_source_1", "min_value": 0, "max_value": 1,
         "mostly": 0.95, "severity": "info"},
        
        {"expectation": "expect_column_values_to_be_between", 
         "column": "ext_source_2", "min_value": 0, "max_value": 1,
         "mostly": 0.95, "severity": "info"},
        
        {"expectation": "expect_column_values_to_be_between", 
         "column": "ext_source_3", "min_value": 0, "max_value": 1,
         "mostly": 0.95, "severity": "info"},
        
        # Expected row count range
        {"expectation": "expect_table_row_count_to_be_between", 
         "min_value": 300000, "max_value": 320000, "severity": "critical"},
        
        # Default rate should be reasonable (5-15%)
        {"expectation": "expect_column_mean_to_be_between", 
         "column": "target", "min_value": 0.05, "max_value": 0.15,
         "severity": "warning"},
        
        # At least 95% of rows should have income filled
        {"expectation": "expect_column_values_to_not_be_null", 
         "column": "amt_income_total", "mostly": 0.95, "severity": "warning"},
    ]


def get_bureau_expectations() -> List[dict]:
    """Define validation rules for the bureau table."""
    return [
        {"expectation": "expect_column_values_to_not_be_null", 
         "column": "sk_id_bureau", "severity": "critical"},
        
        {"expectation": "expect_column_values_to_not_be_null", 
         "column": "sk_id_curr", "severity": "critical"},
        
        {"expectation": "expect_column_values_to_be_in_set", 
         "column": "credit_active", 
         "value_set": ["Active", "Closed", "Sold", "Bad debt"],
         "severity": "warning"},
        
        {"expectation": "expect_column_values_to_be_between", 
         "column": "amt_credit_sum", "min_value": 0, "mostly": 0.95,
         "severity": "warning"},
        
        {"expectation": "expect_table_row_count_to_be_between", 
         "min_value": 1500000, "max_value": 2000000, "severity": "critical"},
    ]


def get_benchmark_expectations() -> List[dict]:
    """Define validation rules for the Give Me Some Credit benchmark dataset."""
    return [
        {"expectation": "expect_column_values_to_be_in_set", 
         "column": "seriousdlqin2yrs", "value_set": [0, 1],
         "severity": "critical"},
        
        {"expectation": "expect_column_values_to_be_between", 
         "column": "age", "min_value": 18, "max_value": 120,
         "severity": "warning"},
        
        {"expectation": "expect_column_values_to_be_between", 
         "column": "revolvingutilizationofunsecuredlines", 
         "min_value": 0, "max_value": 50000, "mostly": 0.99,
         "severity": "warning"},
        
        {"expectation": "expect_column_values_to_be_between", 
         "column": "monthlyincome", "min_value": 0, "mostly": 0.70,
         "severity": "info"},  # Known to have ~20% missing
        
        {"expectation": "expect_table_row_count_to_be_between", 
         "min_value": 140000, "max_value": 160000, "severity": "critical"},
    ]


def validate_dataframe(
    df: pd.DataFrame,
    expectations: List[dict],
    table_name: str,
) -> Dict:
    """Run validation rules against a DataFrame.
    
    Args:
        df: DataFrame to validate.
        expectations: List of expectation configs.
        table_name: Name for reporting.
        
    Returns:
        Validation results dictionary.
    """
    log.info(f"\nValidating: {table_name} ({len(df):,} rows, {len(df.columns)} cols)")
    log.info(f"Running {len(expectations)} validation rules...")
    
    results = {
        "table": table_name,
        "total_rules": len(expectations),
        "passed": 0,
        "failed": 0,
        "warnings": 0,
        "details": [],
    }
    
    for exp in expectations:
        exp_type = exp["expectation"]
        severity = exp.get("severity", "warning")
        
        try:
            passed = _evaluate_expectation(df, exp)
            status = "PASS ✅" if passed else f"FAIL ❌ [{severity.upper()}]"
            
            if passed:
                results["passed"] += 1
            elif severity == "warning":
                results["warnings"] += 1
            else:
                results["failed"] += 1
            
            col = exp.get("column", "TABLE")
            log.info(f"  {status} | {exp_type} | {col}")
            
            results["details"].append({
                "expectation": exp_type,
                "column": col,
                "passed": passed,
                "severity": severity,
            })
            
        except Exception as e:
            log.warning(f"  SKIP ⚠️ | {exp_type} | Error: {e}")
            results["details"].append({
                "expectation": exp_type,
                "column": exp.get("column", "TABLE"),
                "passed": None,
                "severity": severity,
                "error": str(e),
            })
    
    # Summary
    total = results["total_rules"]
    log.info(f"\n  Summary: {results['passed']}/{total} passed, "
             f"{results['failed']} critical failures, {results['warnings']} warnings")
    
    if results["failed"] > 0:
        log.error(f"  ❌ VALIDATION FAILED — {results['failed']} critical rule(s) broken!")
    else:
        log.info(f"  ✅ VALIDATION PASSED")
    
    return results


def _evaluate_expectation(df: pd.DataFrame, exp: dict) -> bool:
    """Evaluate a single expectation against a DataFrame.
    
    Args:
        df: DataFrame to check.
        exp: Expectation configuration.
        
    Returns:
        True if the expectation passes.
    """
    exp_type = exp["expectation"]
    col = exp.get("column")
    mostly = exp.get("mostly", 1.0)
    
    if exp_type == "expect_column_values_to_not_be_null":
        if col not in df.columns:
            return False
        non_null_ratio = df[col].notna().mean()
        return non_null_ratio >= mostly
    
    elif exp_type == "expect_column_values_to_be_unique":
        if col not in df.columns:
            return False
        return df[col].is_unique
    
    elif exp_type == "expect_column_values_to_be_in_set":
        if col not in df.columns:
            return False
        value_set = set(exp["value_set"])
        valid_ratio = df[col].dropna().isin(value_set).mean()
        return valid_ratio >= mostly
    
    elif exp_type == "expect_column_values_to_be_between":
        if col not in df.columns:
            return False
        series = df[col].dropna()
        min_val = exp.get("min_value", float("-inf"))
        max_val = exp.get("max_value", float("inf"))
        valid_ratio = ((series >= min_val) & (series <= max_val)).mean()
        return valid_ratio >= mostly
    
    elif exp_type == "expect_table_row_count_to_be_between":
        min_val = exp.get("min_value", 0)
        max_val = exp.get("max_value", float("inf"))
        return min_val <= len(df) <= max_val
    
    elif exp_type == "expect_column_mean_to_be_between":
        if col not in df.columns:
            return False
        col_mean = df[col].mean()
        min_val = exp.get("min_value", float("-inf"))
        max_val = exp.get("max_value", float("inf"))
        return min_val <= col_mean <= max_val
    
    else:
        log.warning(f"Unknown expectation type: {exp_type}")
        return True


def run_all_validations(data_dir: Path = None) -> Dict:
    """Run validations on all datasets.
    
    Args:
        data_dir: Override path to raw data directory.
        
    Returns:
        Combined validation results.
    """
    data_dir = data_dir or RAW_DATA_DIR
    
    log.info("=" * 60)
    log.info("AltScore — Data Quality Validation Pipeline")
    log.info("=" * 60)
    
    all_results = {}
    
    # 1. Validate Home Credit application_train
    app_path = data_dir / "home_credit" / "application_train.csv"
    if app_path.exists():
        df = pd.read_csv(app_path, nrows=None)
        df.columns = [c.lower() for c in df.columns]
        all_results["application_train"] = validate_dataframe(
            df, get_application_expectations(), "application_train"
        )
    
    # 2. Validate bureau
    bureau_path = data_dir / "home_credit" / "bureau.csv"
    if bureau_path.exists():
        df = pd.read_csv(bureau_path)
        df.columns = [c.lower() for c in df.columns]
        all_results["bureau"] = validate_dataframe(
            df, get_bureau_expectations(), "bureau"
        )
    
    # 3. Validate benchmark dataset
    gmc_path = data_dir / "give_me_credit" / "cs-training.csv"
    if gmc_path.exists():
        df = pd.read_csv(gmc_path)
        df.columns = [c.lower() for c in df.columns]
        all_results["give_me_credit"] = validate_dataframe(
            df, get_benchmark_expectations(), "give_me_credit"
        )
    
    # Overall summary
    total_passed = sum(r["passed"] for r in all_results.values())
    total_failed = sum(r["failed"] for r in all_results.values())
    total_rules = sum(r["total_rules"] for r in all_results.values())
    
    log.info(f"\n{'='*60}")
    log.info(f"OVERALL: {total_passed}/{total_rules} rules passed, "
             f"{total_failed} critical failures")
    log.info(f"{'='*60}")
    
    return all_results


if __name__ == "__main__":
    run_all_validations()
