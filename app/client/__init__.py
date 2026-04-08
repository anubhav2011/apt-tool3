"""External service clients (S3, etc.)."""

from app.client.s3_client import create_s3_client

__all__ = ["create_s3_client"]
