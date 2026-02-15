"""
Example: Chat completion using Cohere on AWS Bedrock.

This example demonstrates the complete workflow:
1. Configure AWS credentials
2. Initialize the Bedrock client
3. Send a chat request using the standard SDK interface
4. Process the response (transparently transformed from Bedrock format)

Prerequisites:
    - AWS credentials configured (environment variables, IAM role, or ~/.aws/credentials)
    - Cohere model access enabled in your AWS Bedrock console
    - pip install cohere boto3
"""

import cohere


def main():
    # Step 1 & 2: Create the Bedrock client.
    # AWS credentials are resolved automatically via boto3's credential chain.
    # You can also pass explicit credentials:
    #   client = cohere.BedrockClientV2(
    #       aws_access_key="AKIA...",
    #       aws_secret_key="...",
    #       aws_region="us-east-1",
    #   )
    client = cohere.BedrockClientV2(aws_region="us-east-1")

    # Step 3: Use the standard Cohere SDK chat interface.
    # The client transparently handles:
    #   - Rewriting the URL to the Bedrock endpoint
    #   - Signing the request with AWS SigV4
    #   - Removing 'model' and 'stream' from the request body
    response = client.chat(
        model="cohere.command-r-plus-v1:0",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What are the main benefits of deploying models on AWS Bedrock?"},
        ],
        temperature=0.3,
        max_tokens=512,
    )

    # Step 4 & 5: Process the response.
    # The response is a standard V2ChatResponse — identical to what the
    # Cohere platform returns. The Bedrock-specific format has been
    # transparently transformed by the SDK's httpx event hooks.
    print("Response ID:", response.id)
    print("Finish Reason:", response.finish_reason)
    print()

    if response.message and response.message.content:
        for block in response.message.content:
            print(block.text)

    print()
    if response.usage:
        print(f"Input tokens:  {response.usage.billed_units.input_tokens}")
        print(f"Output tokens: {response.usage.billed_units.output_tokens}")


if __name__ == "__main__":
    main()
