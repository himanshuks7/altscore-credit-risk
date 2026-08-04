"""
AWS S3 Upload Utility

Uploads raw data files to S3 for cloud-based data lake architecture.
Supports multipart uploads for large files.
"""

import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import S3_CONFIG, RAW_DATA_DIR
from src.utils.logger import get_logger

log = get_logger(__name__)


def get_s3_client():
    """Create an authenticated S3 client.
    
    Returns:
        boto3 S3 client instance.
    """
    import boto3
    
    client = boto3.client(
        "s3",
        region_name=S3_CONFIG["region"],
    )
    log.info(f"S3 client created for region: {S3_CONFIG['region']}")
    return client


def upload_file_to_s3(
    local_path: Path,
    s3_key: str,
    bucket: str = None,
) -> str:
    """Upload a single file to S3.
    
    Args:
        local_path: Local file path.
        s3_key: S3 object key (path within bucket).
        bucket: S3 bucket name (defaults to config).
        
    Returns:
        S3 URI of the uploaded file.
    """
    bucket = bucket or S3_CONFIG["bucket_name"]
    client = get_s3_client()
    
    file_size_mb = local_path.stat().st_size / (1024 * 1024)
    log.info(f"Uploading {local_path.name} ({file_size_mb:.1f} MB) → s3://{bucket}/{s3_key}")
    
    # Use multipart upload for files > 100MB
    from boto3.s3.transfer import TransferConfig
    config = TransferConfig(
        multipart_threshold=100 * 1024 * 1024,  # 100 MB
        multipart_chunksize=50 * 1024 * 1024,    # 50 MB chunks
        max_concurrency=4,
    )
    
    client.upload_file(
        str(local_path),
        bucket,
        s3_key,
        Config=config,
    )
    
    s3_uri = f"s3://{bucket}/{s3_key}"
    log.info(f"  ✅ Uploaded: {s3_uri}")
    return s3_uri


def upload_dataset_to_s3(
    dataset_name: str = "home_credit",
    prefix: str = None,
) -> list:
    """Upload all files from a dataset directory to S3.
    
    Args:
        dataset_name: Name of the dataset directory under data/raw/.
        prefix: S3 prefix (defaults to raw/{dataset_name}/).
        
    Returns:
        List of uploaded S3 URIs.
    """
    data_dir = RAW_DATA_DIR / dataset_name
    prefix = prefix or f"{S3_CONFIG['raw_prefix']}{dataset_name}/"
    
    if not data_dir.exists():
        log.error(f"Dataset directory not found: {data_dir}")
        return []
    
    csv_files = sorted(data_dir.glob("*.csv"))
    log.info(f"Found {len(csv_files)} CSV files in {data_dir}")
    
    uploaded = []
    for csv_file in csv_files:
        s3_key = f"{prefix}{csv_file.name}"
        uri = upload_file_to_s3(csv_file, s3_key)
        uploaded.append(uri)
    
    log.info(f"\nUploaded {len(uploaded)} files to S3")
    return uploaded


def upload_all_datasets() -> dict:
    """Upload all raw datasets to S3.
    
    Returns:
        Dictionary mapping dataset names to lists of S3 URIs.
    """
    log.info("=" * 60)
    log.info("AltScore — S3 Data Upload Pipeline")
    log.info("=" * 60)
    
    results = {}
    
    for dataset in ["home_credit", "give_me_credit"]:
        log.info(f"\nUploading: {dataset}")
        uris = upload_dataset_to_s3(dataset)
        results[dataset] = uris
    
    log.info("\n" + "=" * 60)
    log.info("S3 upload complete ✅")
    log.info("=" * 60)
    
    return results


if __name__ == "__main__":
    upload_all_datasets()
