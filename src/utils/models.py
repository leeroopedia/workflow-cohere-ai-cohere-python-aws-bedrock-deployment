"""
Bedrock model ID registry and helpers.

Cohere models on Bedrock use specific model identifiers that differ from
the Cohere platform. This module provides a mapping from friendly names
to Bedrock model ARN-style IDs.
"""

from typing import Optional

# Mapping of friendly names to Bedrock model identifiers.
# Updated as of early 2025. Check AWS docs for the latest models.
BEDROCK_COHERE_MODELS = {
    # Chat / text generation models
    "command-r-plus": "cohere.command-r-plus-v1:0",
    "command-r": "cohere.command-r-v1:0",
    "command": "cohere.command-text-v14:0",
    "command-light": "cohere.command-light-text-v14:0",
    # Embedding models
    "embed-english-v3": "cohere.embed-english-v3:0",
    "embed-multilingual-v3": "cohere.embed-multilingual-v3:0",
    # Rerank models
    "rerank-v3.5": "cohere.rerank-v3-5:0",
}


def get_model_id(name_or_id: str) -> str:
    """Resolve a model name to a Bedrock model ID.

    Accepts either a friendly name (e.g. ``"command-r-plus"``) or an
    already-qualified Bedrock model ID (e.g. ``"cohere.command-r-plus-v1:0"``).

    Args:
        name_or_id: Friendly model name or full Bedrock model ID.

    Returns:
        The Bedrock model identifier string.
    """
    return BEDROCK_COHERE_MODELS.get(name_or_id, name_or_id)
