#!/usr/bin/env python3
"""
Send a chat message to a Cohere model on AWS Bedrock.

Usage:
    python scripts/chat.py "What is machine learning?"
    python scripts/chat.py --model cohere.command-r-v1:0 "Explain quantum computing"
    python scripts/chat.py --region us-west-2 --stream "Tell me a story"
    python scripts/chat.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_bedrock_client_v2
from src.aws import resolve_aws_credentials, validate_bedrock_region
from src.utils import get_model_id, print_chat_response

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
        "message",
        help="The message to send to the model.",
    )
    parser.add_argument(
        "--model",
        default="cohere.command-r-plus-v1:0",
        help="Bedrock model ID or friendly name (default: cohere.command-r-plus-v1:0).",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="AWS region (default: from environment or boto3 config).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature (default: 0.3).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate (default: 1024).",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="Optional system prompt.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming mode for real-time token output.",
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

    # Resolve model ID
    model_id = get_model_id(args.model)
    logger.info("Using model: %s", model_id)

    # Create client
    client = create_bedrock_client_v2(
        aws_access_key=creds.access_key,
        aws_secret_key=creds.secret_key,
        aws_session_token=creds.session_token,
        aws_region=creds.region,
        timeout=args.timeout,
    )

    # Build messages
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.message})

    if args.stream:
        # Streaming mode
        logger.info("Sending streaming chat request...")
        print("-" * 60)
        full_text = ""
        for event in client.chat_stream(
            model=model_id,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        ):
            if event.type == "content-delta":
                chunk = event.delta.message.content.text
                print(chunk, end="", flush=True)
                full_text += chunk
            elif event.type == "message-end":
                print()  # newline after streaming
                print("-" * 60)
                if event.delta and event.delta.usage:
                    usage = event.delta.usage
                    print(f"Finish reason: {event.delta.finish_reason}")
                    if hasattr(usage, "billed_units") and usage.billed_units:
                        bu = usage.billed_units
                        print(
                            f"Billed units: input={getattr(bu, 'input_tokens', 'N/A')}, "
                            f"output={getattr(bu, 'output_tokens', 'N/A')}"
                        )
        logger.info("Streaming complete.")
    else:
        # Non-streaming mode
        logger.info("Sending chat request...")
        response = client.chat(
            model=model_id,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        print_chat_response(response)

    logger.info("Done.")


if __name__ == "__main__":
    main()
