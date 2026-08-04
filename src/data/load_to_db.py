"""
Data Loading Module

Loads downloaded CSV files into PostgreSQL database.
Creates schemas and tables, handles chunked loading for large files.
"""

import pandas as pd
from pathlib import Path
from sqlalchemy import text
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import RAW_DATA_DIR, HOME_CREDIT_TABLES
from src.utils.db import get_engine, create_schema
from src.utils.logger import get_logger

log = get_logger(__name__)

# Chunk size for loading large CSV files (to manage memory)
CHUNK_SIZE = 50_000


def load_csv_to_postgres(
    csv_path: Path,
    table_name: str,
    schema: str = "raw",
    if_exists: str = "replace",
    chunk_size: int = CHUNK_SIZE,
) -> int:
    """Load a CSV file into a PostgreSQL table with chunked processing.
    
    Args:
        csv_path: Path to the CSV file.
        table_name: Target table name in PostgreSQL.
        schema: Database schema (default: 'raw').
        if_exists: How to handle existing table ('replace', 'append', 'fail').
        chunk_size: Number of rows per chunk for large files.
        
    Returns:
        Total number of rows loaded.
    """
    engine = get_engine()
    
    file_size_mb = csv_path.stat().st_size / (1024 * 1024)
    log.info(f"Loading {csv_path.name} ({file_size_mb:.1f} MB) → {schema}.{table_name}")
    
    total_rows = 0
    first_chunk = True
    
    # Read and load in chunks to handle large files
    for chunk_df in tqdm(
        pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False),
        desc=f"Loading {table_name}",
    ):
        # Clean column names: lowercase, replace spaces with underscores
        chunk_df.columns = [
            col.lower().replace(" ", "_").replace("(", "").replace(")", "")
            for col in chunk_df.columns
        ]
        
        # Write to database
        mode = if_exists if first_chunk else "append"
        chunk_df.to_sql(
            name=table_name,
            con=engine,
            schema=schema,
            if_exists=mode,
            index=False,
            method="multi",
        )
        
        total_rows += len(chunk_df)
        first_chunk = False
    
    log.info(f"  ✅ Loaded {total_rows:,} rows into {schema}.{table_name}")
    return total_rows


def load_home_credit_data() -> dict:
    """Load all Home Credit tables into PostgreSQL.
    
    Returns:
        Dictionary mapping table names to row counts.
    """
    home_credit_dir = RAW_DATA_DIR / "home_credit"
    
    if not home_credit_dir.exists():
        log.error(f"Home Credit data not found at {home_credit_dir}")
        log.error("Run `python src/data/download.py` first.")
        raise FileNotFoundError(f"Data directory not found: {home_credit_dir}")
    
    create_schema("raw")
    create_schema("staging")
    create_schema("marts")
    
    results = {}
    
    for table_name, config in HOME_CREDIT_TABLES.items():
        csv_path = home_credit_dir / config["filename"]
        
        if not csv_path.exists():
            log.warning(f"  ⚠️ File not found: {csv_path.name}. Skipping.")
            continue
        
        row_count = load_csv_to_postgres(
            csv_path=csv_path,
            table_name=table_name,
            schema="raw",
        )
        
        results[table_name] = row_count
        
        # Verify against expected row count
        expected = config.get("expected_rows")
        if expected and abs(row_count - expected) > 100:
            log.warning(
                f"  ⚠️ Row count mismatch for {table_name}: "
                f"expected {expected:,}, got {row_count:,}"
            )
    
    return results


def load_benchmark_data() -> dict:
    """Load the Give Me Some Credit benchmark dataset.
    
    Returns:
        Dictionary with table name and row count.
    """
    gmc_dir = RAW_DATA_DIR / "give_me_credit"
    csv_path = gmc_dir / "cs-training.csv"
    
    if not csv_path.exists():
        log.warning("Give Me Some Credit data not found. Skipping benchmark load.")
        return {}
    
    create_schema("benchmark")
    
    row_count = load_csv_to_postgres(
        csv_path=csv_path,
        table_name="give_me_credit",
        schema="benchmark",
    )
    
    return {"give_me_credit": row_count}


def load_all_data() -> dict:
    """Load all datasets into PostgreSQL.
    
    Returns:
        Combined results dictionary.
    """
    log.info("=" * 60)
    log.info("AltScore — Data Loading Pipeline")
    log.info("=" * 60)
    
    all_results = {}
    
    # 1. Home Credit (Primary — 7 tables)
    log.info("\n[1/2] Loading Home Credit Default Risk data...")
    hc_results = load_home_credit_data()
    all_results.update(hc_results)
    
    # 2. Give Me Some Credit (Benchmark)
    log.info("\n[2/2] Loading Give Me Some Credit benchmark data...")
    gmc_results = load_benchmark_data()
    all_results.update(gmc_results)
    
    # Summary
    log.info("\n" + "=" * 60)
    log.info("Data Loading Summary:")
    log.info("-" * 40)
    total = 0
    for table, count in all_results.items():
        log.info(f"  {table:.<35} {count:>12,} rows")
        total += count
    log.info("-" * 40)
    log.info(f"  {'TOTAL':.<35} {total:>12,} rows")
    log.info("=" * 60)
    
    return all_results


if __name__ == "__main__":
    load_all_data()
