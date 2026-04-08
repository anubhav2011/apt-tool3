"""
Shared boto3 S3 client factory.

Centralizes connection settings so services reuse one place for credentials,
region, and retry policy.
"""

from __future__ import annotations

from typing import Any, Optional

import boto3
from botocore.config import Config

from app.core.config import S3Config


def create_s3_client(s3_config: Optional[S3Config] = None) -> Any:
    """
    Build a low-level S3 client from ``S3Config`` (env-driven).

    When access keys are empty, boto3 uses the default credential chain
    (instance profile, shared config, etc.).
    """
    cfg = s3_config or S3Config()
    return boto3.client(
        "s3",
        region_name=cfg.REGION_NAME or None,
        aws_access_key_id=cfg.ACCESS_KEY_ID or None,
        aws_secret_access_key=cfg.SECRET_ACCESS_KEY or None,
        aws_session_token=cfg.SESSION_TOKEN or None,
        config=Config(retries={"max_attempts": 5, "mode": "standard"}),
    )
