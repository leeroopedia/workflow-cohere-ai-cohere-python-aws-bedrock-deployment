"""
Response formatting utilities.

Provides human-readable output functions for Cohere API responses
returned through the Bedrock client.
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def print_chat_response(response: Any) -> None:
    """Print a formatted chat response.

    Args:
        response: A ``V2ChatResponse`` object from the Cohere SDK.
    """
    print("=" * 60)
    print("CHAT RESPONSE")
    print("=" * 60)
    print(f"ID:            {response.id}")
    print(f"Finish Reason: {response.finish_reason}")
    print("-" * 60)

    if response.message and response.message.content:
        for block in response.message.content:
            print(block.text)
    else:
        print("(no content)")

    print("-" * 60)
    if response.usage:
        _print_usage(response.usage)
    print("=" * 60)


def print_embed_response(response: Any, max_dims: int = 5) -> None:
    """Print a formatted embed response.

    Args:
        response: An ``EmbedResponse`` object from the Cohere SDK.
        max_dims: Maximum number of embedding dimensions to display.
    """
    print("=" * 60)
    print("EMBED RESPONSE")
    print("=" * 60)

    embeddings = getattr(response, "embeddings", None)
    if embeddings is not None:
        if isinstance(embeddings, list):
            # EmbeddingsFloatsEmbedResponse
            print(f"Number of embeddings: {len(embeddings)}")
            for i, emb in enumerate(embeddings[:3]):
                dims_display = emb[:max_dims]
                print(f"  [{i}] dims={len(emb)}, first {max_dims}: {dims_display}")
            if len(embeddings) > 3:
                print(f"  ... and {len(embeddings) - 3} more")
        else:
            # EmbeddingsByTypeEmbedResponse
            print(f"Embedding types: {type(embeddings).__name__}")
            if hasattr(embeddings, "float_") and embeddings.float_:
                float_embs = embeddings.float_
                print(f"  float embeddings: {len(float_embs)}")
                for i, emb in enumerate(float_embs[:3]):
                    dims_display = emb[:max_dims]
                    print(f"    [{i}] dims={len(emb)}, first {max_dims}: {dims_display}")

    if hasattr(response, "meta") and response.meta:
        _print_usage_meta(response.meta)
    print("=" * 60)


def print_rerank_response(response: Any) -> None:
    """Print a formatted rerank response.

    Args:
        response: A ``V2RerankResponse`` or ``RerankResponse`` object.
    """
    print("=" * 60)
    print("RERANK RESPONSE")
    print("=" * 60)

    results = getattr(response, "results", [])
    print(f"Number of results: {len(results)}")
    print("-" * 60)

    for result in results:
        print(f"  Index: {result.index}  |  Score: {result.relevance_score:.4f}")
        if hasattr(result, "document") and result.document:
            text = getattr(result.document, "text", str(result.document))
            if len(text) > 100:
                text = text[:100] + "..."
            print(f"    Text: {text}")

    if hasattr(response, "meta") and response.meta:
        _print_usage_meta(response.meta)
    print("=" * 60)


def _print_usage(usage: Any) -> None:
    """Print token usage information."""
    if hasattr(usage, "billed_units") and usage.billed_units:
        bu = usage.billed_units
        print(f"Billed Units:  input={getattr(bu, 'input_tokens', 'N/A')}, "
              f"output={getattr(bu, 'output_tokens', 'N/A')}")
    if hasattr(usage, "tokens") and usage.tokens:
        t = usage.tokens
        print(f"Tokens:        input={getattr(t, 'input_tokens', 'N/A')}, "
              f"output={getattr(t, 'output_tokens', 'N/A')}")


def _print_usage_meta(meta: Any) -> None:
    """Print API meta usage information."""
    if hasattr(meta, "billed_units") and meta.billed_units:
        bu = meta.billed_units
        print(f"Billed Units:  input={getattr(bu, 'input_tokens', 'N/A')}, "
              f"output={getattr(bu, 'output_tokens', 'N/A')}")
