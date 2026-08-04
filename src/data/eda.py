"""
Exploratory Data Analysis Module

Generates comprehensive data profiling reports for all datasets:
- Missing value analysis
- Distribution analysis
- Outlier detection
- Correlation analysis
- Target variable analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, HOME_CREDIT_TABLES
from src.utils.logger import get_logger

log = get_logger(__name__)

# Plot style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
FIGSIZE = (14, 6)
REPORTS_DIR = PROCESSED_DATA_DIR / "eda_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def analyze_missing_values(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Analyze missing values in a DataFrame.
    
    Args:
        df: Input DataFrame.
        table_name: Name for logging purposes.
        
    Returns:
        DataFrame with missing value statistics per column.
    """
    total = len(df)
    missing = df.isnull().sum()
    missing_pct = (missing / total * 100).round(2)
    
    missing_report = pd.DataFrame({
        "column": df.columns,
        "missing_count": missing.values,
        "missing_pct": missing_pct.values,
        "dtype": df.dtypes.values,
        "n_unique": df.nunique().values,
    })
    missing_report = missing_report.sort_values("missing_pct", ascending=False)
    
    cols_with_missing = (missing_pct > 0).sum()
    cols_over_50 = (missing_pct > 50).sum()
    
    log.info(f"\n[{table_name}] Missing Value Summary:")
    log.info(f"  Total columns: {len(df.columns)}")
    log.info(f"  Columns with missing values: {cols_with_missing}")
    log.info(f"  Columns with >50% missing: {cols_over_50}")
    
    return missing_report


def analyze_target_distribution(df: pd.DataFrame) -> dict:
    """Analyze the target variable distribution.
    
    Args:
        df: DataFrame containing the TARGET column.
        
    Returns:
        Dictionary with target distribution statistics.
    """
    if "target" not in df.columns:
        log.warning("TARGET column not found in DataFrame")
        return {}
    
    target_counts = df["target"].value_counts()
    target_pct = df["target"].value_counts(normalize=True) * 100
    
    stats = {
        "total_records": len(df),
        "default_count": int(target_counts.get(1, 0)),
        "non_default_count": int(target_counts.get(0, 0)),
        "default_rate_pct": round(float(target_pct.get(1, 0)), 2),
        "imbalance_ratio": round(
            target_counts.get(0, 1) / max(target_counts.get(1, 1), 1), 1
        ),
    }
    
    log.info(f"\nTarget Distribution:")
    log.info(f"  Non-Default (0): {stats['non_default_count']:,} ({100 - stats['default_rate_pct']:.1f}%)")
    log.info(f"  Default (1):     {stats['default_count']:,} ({stats['default_rate_pct']:.1f}%)")
    log.info(f"  Imbalance ratio: {stats['imbalance_ratio']}:1")
    
    return stats


def analyze_numerical_distributions(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Generate descriptive statistics for numerical columns.
    
    Args:
        df: Input DataFrame.
        table_name: Name for reporting.
        
    Returns:
        DataFrame with extended descriptive statistics.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns
    
    stats = df[num_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    
    # Add skewness and kurtosis
    skew = df[num_cols].skew()
    kurt = df[num_cols].kurtosis()
    
    stats.loc["skewness"] = skew
    stats.loc["kurtosis"] = kurt
    
    log.info(f"\n[{table_name}] Numerical columns: {len(num_cols)}")
    
    # Flag highly skewed columns (candidates for log transform)
    highly_skewed = skew[skew.abs() > 2].index.tolist()
    if highly_skewed:
        log.info(f"  Highly skewed columns (|skew| > 2): {highly_skewed[:10]}")
    
    return stats.T


def detect_outliers(df: pd.DataFrame, table_name: str, method: str = "iqr") -> pd.DataFrame:
    """Detect outliers using IQR or Z-score method.
    
    Args:
        df: Input DataFrame.
        table_name: Name for reporting.
        method: Detection method ('iqr' or 'zscore').
        
    Returns:
        DataFrame with outlier counts per column.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns
    outlier_report = []
    
    for col in num_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue
        
        if method == "iqr":
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (series < lower) | (series > upper)
        else:  # zscore
            z = np.abs((series - series.mean()) / series.std())
            outlier_mask = z > 3
        
        n_outliers = outlier_mask.sum()
        if n_outliers > 0:
            outlier_report.append({
                "column": col,
                "n_outliers": n_outliers,
                "outlier_pct": round(n_outliers / len(series) * 100, 2),
                "min_value": series.min(),
                "max_value": series.max(),
                "median_value": series.median(),
            })
    
    outlier_df = pd.DataFrame(outlier_report).sort_values("outlier_pct", ascending=False)
    
    log.info(f"\n[{table_name}] Outlier Detection ({method.upper()}):")
    log.info(f"  Columns with outliers: {len(outlier_df)}")
    
    if len(outlier_df) > 0:
        top_outliers = outlier_df.head(5)
        for _, row in top_outliers.iterrows():
            log.info(f"  {row['column']}: {row['n_outliers']:,} outliers ({row['outlier_pct']}%)")
    
    return outlier_df


def analyze_thin_file_ratio(app_df: pd.DataFrame, bureau_df: pd.DataFrame) -> dict:
    """Analyze the proportion of thin-file (credit invisible) borrowers.
    
    This is the key metric for the project's business case.
    
    Args:
        app_df: Application training data.
        bureau_df: Bureau data (external credit history).
        
    Returns:
        Dictionary with thin-file analysis results.
    """
    total_applicants = app_df["sk_id_curr"].nunique()
    applicants_with_bureau = bureau_df["sk_id_curr"].nunique()
    thin_file_count = total_applicants - applicants_with_bureau
    
    stats = {
        "total_applicants": total_applicants,
        "with_bureau_history": applicants_with_bureau,
        "thin_file_count": thin_file_count,
        "thin_file_pct": round(thin_file_count / total_applicants * 100, 1),
        "with_bureau_pct": round(applicants_with_bureau / total_applicants * 100, 1),
    }
    
    log.info(f"\n{'='*50}")
    log.info(f"THIN-FILE BORROWER ANALYSIS (Key Business Metric)")
    log.info(f"{'='*50}")
    log.info(f"  Total applicants:          {stats['total_applicants']:,}")
    log.info(f"  With bureau history:       {stats['with_bureau_history']:,} ({stats['with_bureau_pct']}%)")
    log.info(f"  THIN-FILE (no bureau):     {stats['thin_file_count']:,} ({stats['thin_file_pct']}%)")
    log.info(f"{'='*50}")
    
    # Compare default rates
    bureau_ids = set(bureau_df["sk_id_curr"].unique())
    app_with_bureau = app_df[app_df["sk_id_curr"].isin(bureau_ids)]
    app_thin_file = app_df[~app_df["sk_id_curr"].isin(bureau_ids)]
    
    if "target" in app_df.columns:
        bureau_default_rate = app_with_bureau["target"].mean() * 100
        thin_default_rate = app_thin_file["target"].mean() * 100
        
        stats["bureau_default_rate"] = round(bureau_default_rate, 2)
        stats["thin_file_default_rate"] = round(thin_default_rate, 2)
        
        log.info(f"  Default rate (with bureau):  {bureau_default_rate:.2f}%")
        log.info(f"  Default rate (thin-file):    {thin_default_rate:.2f}%")
    
    return stats


def plot_missing_values(missing_report: pd.DataFrame, table_name: str) -> Path:
    """Generate missing values visualization.
    
    Args:
        missing_report: Output from analyze_missing_values.
        table_name: Name for the plot title.
        
    Returns:
        Path to saved plot.
    """
    # Filter to columns with missing values only
    with_missing = missing_report[missing_report["missing_pct"] > 0].head(30)
    
    if len(with_missing) == 0:
        log.info(f"No missing values in {table_name}")
        return None
    
    fig, ax = plt.subplots(figsize=(12, max(6, len(with_missing) * 0.3)))
    
    colors = ["#e74c3c" if pct > 50 else "#f39c12" if pct > 20 else "#2ecc71" 
              for pct in with_missing["missing_pct"]]
    
    ax.barh(with_missing["column"], with_missing["missing_pct"], color=colors)
    ax.set_xlabel("Missing %")
    ax.set_title(f"Missing Values: {table_name}", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    
    # Add percentage labels
    for i, (_, row) in enumerate(with_missing.iterrows()):
        ax.text(row["missing_pct"] + 0.5, i, f"{row['missing_pct']:.1f}%", 
                va="center", fontsize=8)
    
    plt.tight_layout()
    
    output_path = REPORTS_DIR / f"missing_values_{table_name}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    log.info(f"Plot saved: {output_path}")
    return output_path


def plot_target_distribution(df: pd.DataFrame) -> Path:
    """Plot target variable distribution.
    
    Args:
        df: DataFrame with TARGET column.
        
    Returns:
        Path to saved plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    
    # Pie chart
    target_counts = df["target"].value_counts()
    labels = ["Repaid (0)", "Default (1)"]
    colors = ["#2ecc71", "#e74c3c"]
    axes[0].pie(target_counts, labels=labels, colors=colors, autopct="%1.1f%%",
                startangle=90, explode=(0, 0.05))
    axes[0].set_title("Target Distribution", fontweight="bold")
    
    # Bar chart
    axes[1].bar(labels, target_counts.values, color=colors, edgecolor="white", linewidth=1.5)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Default vs Non-Default", fontweight="bold")
    for i, v in enumerate(target_counts.values):
        axes[1].text(i, v + 1000, f"{v:,}", ha="center", fontweight="bold")
    
    plt.suptitle("Loan Default Distribution (Class Imbalance)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    output_path = REPORTS_DIR / "target_distribution.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    log.info(f"Plot saved: {output_path}")
    return output_path


def run_full_eda(data_dir: Path = None) -> dict:
    """Run the complete EDA pipeline on all datasets.
    
    Args:
        data_dir: Override data directory path.
        
    Returns:
        Dictionary with all EDA results.
    """
    data_dir = data_dir or RAW_DATA_DIR / "home_credit"
    
    log.info("=" * 60)
    log.info("AltScore — Exploratory Data Analysis")
    log.info("=" * 60)
    
    results = {}
    
    # Load main application table
    app_path = data_dir / "application_train.csv"
    if not app_path.exists():
        log.error(f"Data not found: {app_path}")
        log.error("Run `python src/data/download.py` first.")
        return results
    
    log.info("\nLoading application_train.csv...")
    app_df = pd.read_csv(app_path)
    app_df.columns = [c.lower() for c in app_df.columns]
    log.info(f"Shape: {app_df.shape}")
    
    # 1. Missing values analysis
    log.info("\n" + "-" * 40)
    log.info("1. MISSING VALUES ANALYSIS")
    log.info("-" * 40)
    missing = analyze_missing_values(app_df, "application_train")
    results["missing_values"] = missing
    plot_missing_values(missing, "application_train")
    
    # 2. Target distribution
    log.info("\n" + "-" * 40)
    log.info("2. TARGET DISTRIBUTION")
    log.info("-" * 40)
    target_stats = analyze_target_distribution(app_df)
    results["target_stats"] = target_stats
    plot_target_distribution(app_df)
    
    # 3. Numerical distributions
    log.info("\n" + "-" * 40)
    log.info("3. NUMERICAL DISTRIBUTIONS")
    log.info("-" * 40)
    num_stats = analyze_numerical_distributions(app_df, "application_train")
    results["numerical_stats"] = num_stats
    
    # 4. Outlier detection
    log.info("\n" + "-" * 40)
    log.info("4. OUTLIER DETECTION")
    log.info("-" * 40)
    outliers = detect_outliers(app_df, "application_train")
    results["outliers"] = outliers
    
    # 5. Thin-file analysis (requires bureau data)
    bureau_path = data_dir / "bureau.csv"
    if bureau_path.exists():
        log.info("\n" + "-" * 40)
        log.info("5. THIN-FILE BORROWER ANALYSIS")
        log.info("-" * 40)
        bureau_df = pd.read_csv(bureau_path)
        bureau_df.columns = [c.lower() for c in bureau_df.columns]
        thin_file = analyze_thin_file_ratio(app_df, bureau_df)
        results["thin_file_analysis"] = thin_file
    
    # Save summary report
    summary_path = REPORTS_DIR / "eda_summary.txt"
    with open(summary_path, "w") as f:
        f.write("AltScore — EDA Summary Report\n")
        f.write("=" * 50 + "\n\n")
        
        if "target_stats" in results:
            f.write("Target Distribution:\n")
            for k, v in results["target_stats"].items():
                f.write(f"  {k}: {v}\n")
            f.write("\n")
        
        if "thin_file_analysis" in results:
            f.write("Thin-File Analysis:\n")
            for k, v in results["thin_file_analysis"].items():
                f.write(f"  {k}: {v}\n")
    
    log.info(f"\nEDA summary saved: {summary_path}")
    log.info("EDA complete ✅")
    
    return results


if __name__ == "__main__":
    run_full_eda()
