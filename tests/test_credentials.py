"""Tests for AWS credential resolution."""

import os
from unittest.mock import patch

from src.aws.credentials import resolve_aws_credentials, validate_bedrock_region


class TestResolveAWSCredentials:
    """Tests for the resolve_aws_credentials function."""

    def test_explicit_credentials(self):
        creds = resolve_aws_credentials(
            aws_access_key="AKIAEXAMPLE",
            aws_secret_key="secret123",
            aws_session_token="token456",
            aws_region="us-east-1",
        )
        assert creds.access_key == "AKIAEXAMPLE"
        assert creds.secret_key == "secret123"
        assert creds.session_token == "token456"
        assert creds.region == "us-east-1"
        assert creds.source == "explicit parameters"

    def test_environment_variables(self):
        env = {
            "AWS_ACCESS_KEY_ID": "AKIAENV",
            "AWS_SECRET_ACCESS_KEY": "envsecret",
            "AWS_SESSION_TOKEN": "envtoken",
            "AWS_DEFAULT_REGION": "eu-west-1",
        }
        with patch.dict(os.environ, env, clear=False):
            creds = resolve_aws_credentials()
            assert creds.access_key == "AKIAENV"
            assert creds.secret_key == "envsecret"
            assert creds.session_token == "envtoken"
            assert creds.region == "eu-west-1"
            assert creds.source == "environment variables"

    def test_fallback_to_boto3(self):
        with patch.dict(os.environ, {}, clear=True):
            # Clear any AWS env vars that might be set
            for key in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                        "AWS_SESSION_TOKEN", "AWS_DEFAULT_REGION", "AWS_REGION"]:
                os.environ.pop(key, None)
            creds = resolve_aws_credentials()
            assert creds.access_key is None
            assert creds.secret_key is None
            assert creds.source == "boto3 default credential chain"


class TestValidateBedrockRegion:
    """Tests for the validate_bedrock_region function."""

    def test_valid_region(self):
        assert validate_bedrock_region("us-east-1") is True

    def test_invalid_region(self):
        assert validate_bedrock_region("mars-west-1") is False

    def test_none_region(self):
        assert validate_bedrock_region(None) is False
