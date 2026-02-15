"""Tests for model ID resolution."""

from src.utils.models import get_model_id, BEDROCK_COHERE_MODELS


class TestGetModelId:
    """Tests for the get_model_id function."""

    def test_friendly_name_resolution(self):
        assert get_model_id("command-r-plus") == "cohere.command-r-plus-v1:0"
        assert get_model_id("embed-english-v3") == "cohere.embed-english-v3:0"

    def test_passthrough_full_id(self):
        full_id = "cohere.command-r-plus-v1:0"
        assert get_model_id(full_id) == full_id

    def test_unknown_name_passthrough(self):
        assert get_model_id("some-future-model:0") == "some-future-model:0"

    def test_all_models_have_cohere_prefix(self):
        for friendly, bedrock_id in BEDROCK_COHERE_MODELS.items():
            assert bedrock_id.startswith("cohere."), (
                f"Model '{friendly}' has unexpected Bedrock ID: {bedrock_id}"
            )
