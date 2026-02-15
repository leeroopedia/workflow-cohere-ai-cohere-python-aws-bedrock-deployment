# Cohere on AWS Bedrock — Python Deployment Workflow

> Access Cohere language models (chat, embeddings, rerank) through AWS Bedrock using the official Cohere Python SDK with transparent SigV4 authentication.

## Overview

### What is this?

This project shows how to use Cohere's language models — Command R+, Embed, and Rerank — when they are hosted on AWS Bedrock, rather than calling the Cohere platform directly. The Cohere Python SDK provides specialized Bedrock client classes that handle all the AWS-specific plumbing (request signing, URL rewriting, response format conversion) behind the scenes, so your application code looks the same whether it targets Cohere or Bedrock.

### Why use this?

When your organization runs on AWS and needs to keep API traffic within your own account, calling the Cohere platform directly may not be an option. Bedrock lets you invoke Cohere models through standard AWS endpoints with IAM-based access control, VPC endpoints, and CloudTrail logging — without managing any infrastructure yourself. This workflow removes the friction of integrating Bedrock's request/response format by letting the SDK do it transparently.

### When to use this?

Use this workflow when:

- Your company requires API calls to stay within your AWS account for compliance or data residency reasons.
- You want to consolidate model access under AWS IAM policies and billing.
- You need VPC-private access to Cohere models without public internet egress.
- You are already using boto3 / AWS credentials and want a familiar authentication flow.

**Example use cases:**

- Running a RAG pipeline where embeddings and reranking must stay within AWS infrastructure
- Building a customer-facing chatbot backed by Command R+ on Bedrock
- Evaluating Cohere models alongside other Bedrock foundation models in a single AWS account

---

## Quick Start

### Prerequisites

- Python 3.10+
- AWS account with Bedrock access enabled for Cohere models
- AWS credentials configured (any method supported by boto3: env vars, IAM role, `~/.aws/credentials`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cohere-ai-cohere-python-aws-bedrock-deployment.git
cd workflow-cohere-ai-cohere-python-aws-bedrock-deployment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Chat with Command R+ on Bedrock
python scripts/chat.py "What are the benefits of serverless architectures?"

# Generate embeddings
python scripts/embed.py "machine learning" "deep learning" "neural networks"

# Rerank documents by relevance
python scripts/rerank.py "best language for data science" \
    "Python is popular for data science" \
    "JavaScript runs in browsers" \
    "R is used for statistical computing"
```

---

## Project Structure

```
workflow-cohere-ai-cohere-python-aws-bedrock-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default model and region settings
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── bedrock_client.py     # Client factory functions
│   ├── aws/
│   │   ├── __init__.py
│   │   └── credentials.py        # Credential resolution & region validation
│   └── utils/
│       ├── __init__.py
│       ├── models.py             # Bedrock model ID registry
│       └── response.py           # Response formatting helpers
├── scripts/
│   ├── chat.py                   # Chat entry point (streaming + non-streaming)
│   ├── embed.py                  # Embedding entry point
│   └── rerank.py                 # Rerank entry point
├── examples/
│   ├── chat_with_bedrock.py      # Minimal chat example
│   ├── streaming_chat.py         # Streaming token output example
│   └── embed_and_rerank.py       # Embed + rerank pipeline example
└── tests/
    ├── __init__.py
    ├── test_credentials.py       # Credential resolution tests
    └── test_models.py            # Model ID resolution tests
```

**Why this structure?**
This is an inference/deployment workflow, so the layout separates client setup (`src/client/`), cloud-provider concerns (`src/aws/`), and shared helpers (`src/utils/`). Entry-point scripts live in `scripts/` for CLI use, while `examples/` contains concise, copy-paste-friendly code for documentation purposes.

---

## Configuration

### Environment Variables

| Variable | Description |
|----------|-------------|
| `AWS_ACCESS_KEY_ID` | AWS access key (optional if using IAM roles) |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key |
| `AWS_SESSION_TOKEN` | Session token for temporary credentials |
| `AWS_DEFAULT_REGION` | Default AWS region |

### Config File

Edit `config/default.yaml` to change default models and parameters:

```yaml
aws:
  region: "us-east-1"

chat:
  model: "cohere.command-r-plus-v1:0"
  temperature: 0.3
  max_tokens: 1024

embed:
  model: "cohere.embed-english-v3:0"
  input_type: "search_document"

rerank:
  model: "cohere.rerank-v3-5:0"
  top_n: 5
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Bedrock model ID or friendly name | Varies by script |
| `--region` | AWS region for the Bedrock endpoint | From env / boto3 config |
| `--temperature` | Sampling temperature (chat only) | `0.3` |
| `--max-tokens` | Max output tokens (chat only) | `1024` |
| `--stream` | Enable streaming output (chat only) | `false` |
| `--input-type` | Embedding purpose (embed only) | `search_document` |
| `--top-n` | Number of reranked results (rerank only) | All documents |

---

## Detailed Usage

### Step-by-Step Workflow

The workflow follows five steps, all handled transparently by the SDK:

**1. Configure AWS Credentials**

The SDK uses boto3 under the hood, so any standard AWS credential method works:
```bash
# Option A: Environment variables
export AWS_ACCESS_KEY_ID="AKIA..."
export AWS_SECRET_ACCESS_KEY="..."
export AWS_DEFAULT_REGION="us-east-1"

# Option B: AWS CLI profile (~/.aws/credentials)
aws configure

# Option C: IAM role (automatic on EC2, ECS, Lambda)
```

**2. Initialize the Bedrock Client**

```python
import cohere

# Uses boto3 credential chain automatically
client = cohere.BedrockClientV2(aws_region="us-east-1")
```

**3. Make API Calls**

Use the same methods as the standard Cohere client:

```python
# Chat
response = client.chat(
    model="cohere.command-r-plus-v1:0",
    messages=[{"role": "user", "content": "Hello!"}],
)

# Embed
response = client.embed(
    texts=["Hello world"],
    model="cohere.embed-english-v3:0",
    input_type="search_document",
)

# Rerank
response = client.rerank(
    model="cohere.rerank-v3-5:0",
    query="search query",
    documents=["doc 1", "doc 2", "doc 3"],
)
```

**4. Response Transformation (automatic)**

Behind the scenes, the SDK's httpx event hooks:
- Rewrite the request URL to `https://bedrock-runtime.{region}.amazonaws.com/model/{model}/invoke`
- Sign the request with AWS SigV4
- Transform the Bedrock response back to standard Cohere types
- Extract token counts from Bedrock-specific HTTP headers

**5. Process Results**

Response objects are identical to standard Cohere platform responses:

```python
print(response.message.content[0].text)  # Chat
print(response.embeddings[0][:5])         # Embed
print(response.results[0].relevance_score) # Rerank
```

### Available Bedrock Model IDs

| Friendly Name | Bedrock Model ID | Type |
|--------------|------------------|------|
| `command-r-plus` | `cohere.command-r-plus-v1:0` | Chat |
| `command-r` | `cohere.command-r-v1:0` | Chat |
| `command` | `cohere.command-text-v14:0` | Chat |
| `command-light` | `cohere.command-light-text-v14:0` | Chat |
| `embed-english-v3` | `cohere.embed-english-v3:0` | Embedding |
| `embed-multilingual-v3` | `cohere.embed-multilingual-v3:0` | Embedding |
| `rerank-v3.5` | `cohere.rerank-v3-5:0` | Rerank |

### Advanced Options

```bash
# Streaming chat with system prompt
python scripts/chat.py --stream --system "You are a pirate" "Where is the treasure?"

# Embed with query input type (for search queries rather than documents)
python scripts/embed.py --input-type search_query "What is machine learning?"

# Rerank with limited results
python scripts/rerank.py --top-n 2 "query" "doc1" "doc2" "doc3" "doc4"

# Use a specific region
python scripts/chat.py --region eu-west-1 "Bonjour!"
```

---

## IAM Permissions

The IAM user or role needs these permissions:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "bedrock:InvokeModel",
                "bedrock:InvokeModelWithResponseStream"
            ],
            "Resource": "arn:aws:bedrock:*::foundation-model/cohere.*"
        }
    ]
}
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints throughout.

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## How It Works (Under the Hood)

The Cohere SDK uses httpx event hooks to intercept HTTP requests and responses:

1. **Request Hook** (`map_request_to_bedrock`): Extracts the `model` from the request body, computes the Bedrock URL (`bedrock-runtime.{region}.amazonaws.com/model/{model}/invoke`), signs the request with `botocore.auth.SigV4Auth`, and strips Bedrock-incompatible fields.

2. **Response Hook** (`map_response_from_bedrock`): For non-streaming responses, parses the Bedrock JSON and reconstructs standard Cohere response types. For streaming, decodes Amazon EventStream base64 payloads into SSE-compatible events. Token counts are read from `X-Amzn-Bedrock-Input-Token-Count` and `X-Amzn-Bedrock-Output-Token-Count` headers.

This means `BedrockClientV2` is a drop-in replacement for `ClientV2` — any code written for the Cohere platform works on Bedrock by changing the client constructor.

---

## References

- [Cohere Python SDK](https://github.com/cohere-ai/cohere-python)
- [Cohere API Documentation](https://docs.cohere.com)
- [Cohere on AWS Bedrock](https://docs.cohere.com/docs/cohere-works-everywhere)
- [AWS Bedrock — Supported Models](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html)
- [AWS Bedrock — Model Access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html)

---

## License

MIT
