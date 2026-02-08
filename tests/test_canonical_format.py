"""Tests for the canonical format validation utilities."""

import pytest

from src.data.canonical_format import (
    format_prompt,
    format_response,
    validate_canonical_format,
)


class TestFormatPrompt:
    def test_basic(self):
        result = format_prompt("What is DPO?")
        assert result == "\n\nHuman: What is DPO?\n\nAssistant:"

    def test_multiline_question(self):
        result = format_prompt("First line\nSecond line")
        assert "First line\nSecond line" in result
        assert result.startswith("\n\nHuman: ")
        assert result.endswith("\n\nAssistant:")


class TestFormatResponse:
    def test_adds_space_prefix(self):
        assert format_response("Hello") == " Hello"

    def test_preserves_existing_prefix(self):
        assert format_response(" Hello") == " Hello"

    def test_empty_string(self):
        assert format_response("") == " "


class TestValidateCanonicalFormat:
    def _make_valid_data(self):
        return {
            "\n\nHuman: Q1\n\nAssistant:": {
                "responses": [" Good answer", " Bad answer"],
                "pairs": [(0, 1)],
                "sft_target": " Good answer",
            }
        }

    def test_valid_data(self):
        assert validate_canonical_format(self._make_valid_data()) is True

    def test_empty_data(self):
        with pytest.raises(ValueError, match="empty"):
            validate_canonical_format({})

    def test_missing_key(self):
        data = self._make_valid_data()
        del data["\n\nHuman: Q1\n\nAssistant:"]["sft_target"]
        with pytest.raises(ValueError, match="keys"):
            validate_canonical_format(data)

    def test_extra_key(self):
        data = self._make_valid_data()
        data["\n\nHuman: Q1\n\nAssistant:"]["extra"] = "value"
        with pytest.raises(ValueError, match="keys"):
            validate_canonical_format(data)

    def test_empty_responses(self):
        data = self._make_valid_data()
        data["\n\nHuman: Q1\n\nAssistant:"]["responses"] = []
        with pytest.raises(ValueError, match="non-empty list"):
            validate_canonical_format(data)

    def test_invalid_pair_index(self):
        data = self._make_valid_data()
        data["\n\nHuman: Q1\n\nAssistant:"]["pairs"] = [(0, 5)]
        with pytest.raises(ValueError, match="out of range"):
            validate_canonical_format(data)

    def test_same_index_pair(self):
        data = self._make_valid_data()
        data["\n\nHuman: Q1\n\nAssistant:"]["pairs"] = [(0, 0)]
        with pytest.raises(ValueError, match="same"):
            validate_canonical_format(data)

    def test_empty_sft_target(self):
        data = self._make_valid_data()
        data["\n\nHuman: Q1\n\nAssistant:"]["sft_target"] = ""
        with pytest.raises(ValueError, match="non-empty string"):
            validate_canonical_format(data)

    def test_multiple_prompts(self):
        data = self._make_valid_data()
        data["\n\nHuman: Q2\n\nAssistant:"] = {
            "responses": [" A", " B", " C"],
            "pairs": [(0, 1), (0, 2), (1, 2)],
            "sft_target": " A",
        }
        assert validate_canonical_format(data) is True
