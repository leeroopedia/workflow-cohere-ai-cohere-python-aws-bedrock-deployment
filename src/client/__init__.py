"""Client initialization and configuration for Cohere on AWS Bedrock."""

from .bedrock_client import create_bedrock_client, create_bedrock_client_v2

__all__ = ["create_bedrock_client", "create_bedrock_client_v2"]
