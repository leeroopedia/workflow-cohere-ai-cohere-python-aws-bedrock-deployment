"""
Bedrock client factory functions.

Provides factory functions to create properly configured BedrockClientV2
instances for accessing Cohere models on AWS Bedrock. Handles credential
resolution, region configuration, and client initialization.

Usage:
    from src.client import create_bedrock_client_v2

    client = create_bedrock_client_v2(aws_region="us-east-1")
    response = client.chat(
        model="cohere.command-r-plus-v1:0",
        messages=[{"role": "user", "content": "Hello!"}],
    )
"""

import logging
from typing import Optional

import cohere

logger = logging.getLogger(__name__)


def create_bedrock_client(
    aws_access_key: Optional[str] = None,
    aws_secret_key: Optional[str] = None,
    aws_session_token: Optional[str] = None,
    aws_region: Optional[str] = None,
    timeout: Optional[float] = None,
) -> cohere.BedrockClient:
    """Create a Cohere BedrockClient (V1 API).

    Note: The V1 BedrockClient does NOT support the rerank endpoint.
    Use ``create_bedrock_client_v2`` for rerank support.

    Args:
        aws_access_key: AWS access key ID. Falls back to boto3 credential chain
            if not provided.
        aws_secret_key: AWS secret access key.
        aws_session_token: AWS session token for temporary credentials.
        aws_region: AWS region (e.g. ``"us-east-1"``). Falls back to the default
            boto3 session region if not provided.
        timeout: HTTP request timeout in seconds.

    Returns:
        A configured ``BedrockClient`` instance.
    """
    logger.info(
        "Creating BedrockClient (V1) for region=%s",
        aws_region or "(default)",
    )
    return cohere.BedrockClient(
        aws_access_key=aws_access_key,
        aws_secret_key=aws_secret_key,
        aws_session_token=aws_session_token,
        aws_region=aws_region,
        timeout=timeout,
    )


def create_bedrock_client_v2(
    aws_access_key: Optional[str] = None,
    aws_secret_key: Optional[str] = None,
    aws_session_token: Optional[str] = None,
    aws_region: Optional[str] = None,
    timeout: Optional[float] = None,
) -> cohere.BedrockClientV2:
    """Create a Cohere BedrockClientV2 (V2 API).

    The V2 client supports all Cohere API endpoints through Bedrock: chat,
    chat_stream, embed, and rerank. Requests are transparently signed with
    AWS SigV4 and routed to the appropriate Bedrock endpoint.

    Args:
        aws_access_key: AWS access key ID. Falls back to boto3 credential chain
            if not provided.
        aws_secret_key: AWS secret access key.
        aws_session_token: AWS session token for temporary credentials.
        aws_region: AWS region (e.g. ``"us-east-1"``). Falls back to the default
            boto3 session region if not provided.
        timeout: HTTP request timeout in seconds.

    Returns:
        A configured ``BedrockClientV2`` instance.

    Example:
        >>> client = create_bedrock_client_v2(aws_region="us-east-1")
        >>> response = client.chat(
        ...     model="cohere.command-r-plus-v1:0",
        ...     messages=[{"role": "user", "content": "Hello!"}],
        ... )
        >>> print(response.message.content[0].text)
    """
    logger.info(
        "Creating BedrockClientV2 for region=%s",
        aws_region or "(default)",
    )
    return cohere.BedrockClientV2(
        aws_access_key=aws_access_key,
        aws_secret_key=aws_secret_key,
        aws_session_token=aws_session_token,
        aws_region=aws_region,
        timeout=timeout,
    )
