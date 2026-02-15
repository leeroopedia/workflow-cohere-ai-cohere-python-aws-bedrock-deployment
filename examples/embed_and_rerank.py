"""
Example: Embed texts and rerank results using Cohere on AWS Bedrock.

Demonstrates using the embed and rerank endpoints through the Bedrock client.
The same SDK interface is used as with the Cohere platform — the Bedrock
transport layer is transparent.

Prerequisites:
    - AWS credentials configured
    - Cohere model access enabled in AWS Bedrock
    - pip install cohere boto3
"""

import cohere


def main():
    client = cohere.BedrockClientV2(aws_region="us-east-1")

    # --- Embedding ---
    documents = [
        "Python is a high-level programming language.",
        "Machine learning uses statistical methods to learn from data.",
        "AWS Bedrock provides access to foundation models.",
        "The weather in Seattle is often rainy.",
    ]

    print("Generating embeddings...")
    embed_response = client.embed(
        texts=documents,
        model="cohere.embed-english-v3:0",
        input_type="search_document",
        embedding_types=["float"],
    )

    print(f"Generated {len(embed_response.embeddings)} embeddings")
    for i, emb in enumerate(embed_response.embeddings):
        print(f"  [{i}] dimensions={len(emb)}, first 3 values={emb[:3]}")

    # --- Reranking ---
    query = "What programming languages are popular for AI?"

    print(f"\nReranking documents for query: '{query}'")
    rerank_response = client.rerank(
        model="cohere.rerank-v3-5:0",
        query=query,
        documents=documents,
        top_n=3,
    )

    print(f"\nTop {len(rerank_response.results)} results:")
    for result in rerank_response.results:
        print(f"  Score: {result.relevance_score:.4f} | [{result.index}] {documents[result.index]}")


if __name__ == "__main__":
    main()
