#!/usr/bin/env python3
"""
Generate text embeddings using a Cohere model on AWS Bedrock.

Usage:
    python scripts/embed.py "machine learning is great" "deep learning is powerful"
    python scripts/embed.py --input-type search_query "What is AI?"
    python scripts/embed.py --model cohere.embed-multilingual-v3:0 "Bonjour le monde"
    python scripts/embed.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_bedrock_client_v2
from src.aws import resolve_aws_credentials, validate_bedrock_region
from src.utils import get_model_id, print_embed_response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "texts",
        nargs="+",
        help="One or more text strings to embed.",
    )
    parser.add_argument(
        "--model",
        default="cohere.embed-english-v3:0",
        help="Bedrock model ID or friendly name (default: cohere.embed-english-v3:0).",
    )
    parser.add_argument(
        "--input-type",
        default="search_document",
        choices=["search_document", "search_query", "classification", "clustering"],
        help="Embedding input type (default: search_document).",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="AWS region (default: from environment or boto3 config).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Request timeout in seconds (default: 300).",
    )
    args = parser.parse_args()

    # Resolve credentials
    creds = resolve_aws_credentials(aws_region=args.region)
    if creds.region:
        validate_bedrock_region(creds.region)

    model_id = get_model_id(args.model)
    logger.info("Using model: %s", model_id)
    logger.info("Embedding %d text(s) with input_type=%s", len(args.texts), args.input_type)

    # Create client — use the V1 embed method via the V2 client
    client = create_bedrock_client_v2(
        aws_access_key=creds.access_key,
        aws_secret_key=creds.secret_key,
        aws_session_token=creds.session_token,
        aws_region=creds.region,
        timeout=args.timeout,
    )

    logger.info("Sending embed request...")
    response = client.embed(
        texts=args.texts,
        model=model_id,
        input_type=args.input_type,
        embedding_types=["float"],
    )

    print_embed_response(response)
    logger.info("Done.")


if __name__ == "__main__":
    main()
