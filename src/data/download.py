"""
Dataset Download Module

Downloads all required datasets from Kaggle:
1. Home Credit Default Risk (primary - alternative data)
2. Give Me Some Credit (benchmark - traditional scoring)

Prerequisites:
    - Kaggle API credentials at ~/.kaggle/kaggle.json
    - Install: pip install kaggle
"""

import os
import zipfile
from pathlib import Path

from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import RAW_DATA_DIR, KAGGLE_DATASETS
from src.utils.logger import get_logger

log = get_logger(__name__)


def check_kaggle_credentials() -> bool:
    """Verify Kaggle API credentials are configured.
    
    Returns:
        True if credentials file exists.
    """
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        log.info("Kaggle credentials found ✅")
        return True
    else:
        log.error(
            "Kaggle credentials not found ❌\n"
            "Please create ~/.kaggle/kaggle.json with your API token.\n"
            "Get it from: https://www.kaggle.com/settings → API → Create New Token"
        )
        return False


def download_competition_data(competition_name: str, output_dir: Path) -> None:
    """Download and extract a Kaggle competition dataset.
    
    Args:
        competition_name: Kaggle competition identifier.
        output_dir: Directory to save downloaded files.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log.info(f"Downloading competition: {competition_name}")
    log.info(f"Target directory: {output_dir}")
    
    api = KaggleApi()
    api.authenticate()
    
    # Download all files for the competition
    api.competition_download_files(
        competition=competition_name,
        path=str(output_dir),
        quiet=False,
    )
    
    # Extract any zip files
    for zip_file in output_dir.glob("*.zip"):
        log.info(f"Extracting: {zip_file.name}")
        with zipfile.ZipFile(zip_file, "r") as zf:
            zf.extractall(output_dir)
        zip_file.unlink()  # Remove zip after extraction
        log.info(f"Extracted and removed: {zip_file.name}")


def download_home_credit() -> Path:
    """Download the Home Credit Default Risk dataset.
    
    Returns:
        Path to the downloaded data directory.
    """
    output_dir = RAW_DATA_DIR / "home_credit"
    
    # Check if already downloaded
    expected_file = output_dir / "application_train.csv"
    if expected_file.exists():
        log.info("Home Credit data already exists. Skipping download.")
        return output_dir
    
    config = KAGGLE_DATASETS["home_credit"]
    download_competition_data(config["competition"], output_dir)
    
    # Verify download
    csv_files = list(output_dir.glob("*.csv"))
    log.info(f"Home Credit download complete: {len(csv_files)} CSV files found")
    
    for f in sorted(csv_files):
        size_mb = f.stat().st_size / (1024 * 1024)
        log.info(f"  → {f.name}: {size_mb:.1f} MB")
    
    return output_dir


def download_give_me_credit() -> Path:
    """Download the Give Me Some Credit benchmark dataset.
    
    Returns:
        Path to the downloaded data directory.
    """
    output_dir = RAW_DATA_DIR / "give_me_credit"
    
    # Check if already downloaded
    expected_file = output_dir / "cs-training.csv"
    if expected_file.exists():
        log.info("Give Me Some Credit data already exists. Skipping download.")
        return output_dir
    
    config = KAGGLE_DATASETS["give_me_credit"]
    download_competition_data(config["competition"], output_dir)
    
    # Verify download
    csv_files = list(output_dir.glob("*.csv"))
    log.info(f"Give Me Some Credit download complete: {len(csv_files)} CSV files found")
    
    return output_dir


def download_all_datasets() -> dict:
    """Download all required datasets.
    
    Returns:
        Dictionary mapping dataset names to their download paths.
    """
    log.info("=" * 60)
    log.info("AltScore — Dataset Download Pipeline")
    log.info("=" * 60)
    
    if not check_kaggle_credentials():
        raise RuntimeError("Kaggle credentials not configured. Aborting.")
    
    paths = {}
    
    # 1. Home Credit (Primary)
    log.info("\n[1/2] Downloading Home Credit Default Risk...")
    paths["home_credit"] = download_home_credit()
    
    # 2. Give Me Some Credit (Benchmark)
    log.info("\n[2/2] Downloading Give Me Some Credit...")
    paths["give_me_credit"] = download_give_me_credit()
    
    log.info("\n" + "=" * 60)
    log.info("All datasets downloaded successfully ✅")
    log.info("=" * 60)
    
    return paths


if __name__ == "__main__":
    download_all_datasets()
