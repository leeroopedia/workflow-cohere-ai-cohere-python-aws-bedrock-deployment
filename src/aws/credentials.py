"""
AWS credential resolution and region validation.

Provides utilities for verifying that AWS credentials are available and
that the target region supports Bedrock with Cohere models.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Regions where AWS Bedrock is available with Cohere models
# See: https://docs.aws.amazon.com/bedrock/latest/userguide/models-regions.html
BEDROCK_COHERE_REGIONS = [
    "us-east-1",
    "us-east-2",
    "us-west-2",
    "ap-southeast-1",
    "ap-southeast-2",
    "ap-northeast-1",
    "eu-central-1",
    "eu-west-1",
    "eu-west-3",
]


@dataclass
class AWSCredentials:
    """Resolved AWS credentials."""

    access_key: Optional[str]
    secret_key: Optional[str]
    session_token: Optional[str]
    region: Optional[str]
    source: str  # Description of where credentials came from


def resolve_aws_credentials(
    aws_access_key: Optional[str] = None,
    aws_secret_key: Optional[str] = None,
    aws_session_token: Optional[str] = None,
    aws_region: Optional[str] = None,
) -> AWSCredentials:
    """Resolve AWS credentials from explicit parameters or environment.

    Credential resolution order:
    1. Explicit parameters (if provided)
    2. Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, etc.)
    3. Falls back to None (boto3 will use its own credential chain: IAM roles,
       config files, etc.)

    Args:
        aws_access_key: Explicit AWS access key ID.
        aws_secret_key: Explicit AWS secret access key.
        aws_session_token: Explicit AWS session token.
        aws_region: Explicit AWS region.

    Returns:
        An ``AWSCredentials`` dataclass with resolved values.
    """
    if aws_access_key and aws_secret_key:
        source = "explicit parameters"
    elif os.environ.get("AWS_ACCESS_KEY_ID"):
        aws_access_key = aws_access_key or os.environ.get("AWS_ACCESS_KEY_ID")
        aws_secret_key = aws_secret_key or os.environ.get("AWS_SECRET_ACCESS_KEY")
        aws_session_token = aws_session_token or os.environ.get("AWS_SESSION_TOKEN")
        source = "environment variables"
    else:
        source = "boto3 default credential chain"

    aws_region = aws_region or os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")

    logger.info("AWS credentials resolved from: %s (region=%s)", source, aws_region or "default")

    return AWSCredentials(
        access_key=aws_access_key,
        secret_key=aws_secret_key,
        session_token=aws_session_token,
        region=aws_region,
        source=source,
    )


def validate_bedrock_region(region: Optional[str]) -> bool:
    """Check if the given region supports Cohere models on Bedrock.

    Args:
        region: AWS region name (e.g. ``"us-east-1"``).

    Returns:
        True if the region is known to support Cohere on Bedrock.
    """
    if region is None:
        logger.warning("No region specified; cannot validate Bedrock availability.")
        return False

    if region in BEDROCK_COHERE_REGIONS:
        return True

    logger.warning(
        "Region '%s' is not in the known list of Bedrock regions with Cohere models. "
        "Known regions: %s. The region list may be outdated — check AWS docs.",
        region,
        ", ".join(BEDROCK_COHERE_REGIONS),
    )
    return False
