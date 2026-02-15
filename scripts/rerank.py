#!/usr/bin/env python3
"""
Rerank documents by relevance to a query using Cohere on AWS Bedrock.

Usage:
    python scripts/rerank.py "What is Python?" "Python is a snake" "Python is a programming language" "Java is a language"
    python scripts/rerank.py --top-n 2 "best pizza" "margherita pizza recipe" "sushi recipe" "pizza dough tips"
    python scripts/rerank.py --help

Note: The first positional argument is the query; all subsequent arguments are documents.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_bedrock_client_v2
from src.aws import resolve_aws_credentials, validate_bedrock_region
from src.utils import get_model_id, print_rerank_response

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
        "query",
        help="The search query.",
    )
    parser.add_argument(
        "documents",
        nargs="+",
        help="Documents to rerank (at least 2).",
    )
    parser.add_argument(
        "--model",
        default="cohere.rerank-v3-5:0",
        help="Bedrock model ID or friendly name (default: cohere.rerank-v3-5:0).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Number of top results to return (default: all).",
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

    if len(args.documents) < 2:
        parser.error("At least 2 documents are required for reranking.")

    # Resolve credentials
    creds = resolve_aws_credentials(aws_region=args.region)
    if creds.region:
        validate_bedrock_region(creds.region)

    model_id = get_model_id(args.model)
    logger.info("Using model: %s", model_id)
    logger.info("Reranking %d documents for query: %s", len(args.documents), args.query)

    # Create V2 client (required for rerank on Bedrock)
    client = create_bedrock_client_v2(
        aws_access_key=creds.access_key,
        aws_secret_key=creds.secret_key,
        aws_session_token=creds.session_token,
        aws_region=creds.region,
        timeout=args.timeout,
    )

    logger.info("Sending rerank request...")
    response = client.rerank(
        model=model_id,
        query=args.query,
        documents=args.documents,
        top_n=args.top_n,
    )

    print_rerank_response(response)
    logger.info("Done.")


if __name__ == "__main__":
    main()
