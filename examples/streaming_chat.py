"""
Example: Streaming chat with Cohere on AWS Bedrock.

Demonstrates real-time token-by-token output using the streaming API.
The SDK handles decoding Bedrock's Amazon EventStream format into
standard Cohere SSE events.

Prerequisites:
    - AWS credentials configured
    - Cohere model access enabled in AWS Bedrock
    - pip install cohere boto3
"""

import cohere


def main():
    client = cohere.BedrockClientV2(aws_region="us-east-1")

    print("Streaming response:")
    print("-" * 40)

    for event in client.chat_stream(
        model="cohere.command-r-plus-v1:0",
        messages=[
            {"role": "user", "content": "Write a haiku about cloud computing."},
        ],
        temperature=0.7,
    ):
        if event.type == "content-delta":
            print(event.delta.message.content.text, end="", flush=True)
        elif event.type == "message-end":
            print()
            print("-" * 40)
            if event.delta and event.delta.finish_reason:
                print(f"Finish reason: {event.delta.finish_reason}")


if __name__ == "__main__":
    main()
