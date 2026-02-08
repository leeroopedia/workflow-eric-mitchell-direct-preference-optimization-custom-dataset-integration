"""
Canonical data format specification for DPO preference datasets.

The DPO training pipeline expects datasets in a specific canonical format.
This module defines that format and provides validation utilities.

Canonical Format:
    A dictionary mapping prompt strings to inner dictionaries with three keys:
    {
        "prompt_text": {
            "responses": ["response_1", "response_2", ...],
            "pairs": [(preferred_idx, dispreferred_idx), ...],
            "sft_target": "best_response_text"
        },
        ...
    }

Conventions:
    - Prompts follow the format: "\\n\\nHuman: {question}\\n\\nAssistant:"
    - Response strings are space-prefixed: " This is the response"
    - Multiple preference pairs per prompt are supported
    - The sft_target is typically the highest-quality response
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Union

logger = logging.getLogger(__name__)

REQUIRED_KEYS = {"responses", "pairs", "sft_target"}

PROMPT_TEMPLATE = "\n\nHuman: {question}\n\nAssistant:"


@dataclass
class CanonicalFormat:
    """Describes the expected canonical data format for a single prompt entry.

    Attributes:
        responses: List of all response strings for this prompt.
        pairs: List of (preferred_index, dispreferred_index) tuples indicating
            preference ordering within the responses list.
        sft_target: The best response string to use during SFT training.
    """

    responses: List[str] = field(default_factory=list)
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    sft_target: str = ""


def format_prompt(question: str) -> str:
    """Format a question into the canonical prompt template.

    Args:
        question: The raw question or instruction text.

    Returns:
        A formatted prompt string following the canonical convention.

    Example:
        >>> format_prompt("What is DPO?")
        '\\n\\nHuman: What is DPO?\\n\\nAssistant:'
    """
    return PROMPT_TEMPLATE.format(question=question)


def format_response(text: str) -> str:
    """Format a response with the expected space prefix.

    Args:
        text: The raw response text.

    Returns:
        The response text with a leading space if not already present.
    """
    if not text.startswith(" "):
        return " " + text
    return text


def validate_canonical_format(data: Dict[str, Dict[str, Union[List, str]]]) -> bool:
    """Validate that a dataset dictionary conforms to the canonical format.

    Checks that:
    - The data is non-empty
    - Each entry has exactly the required keys: responses, pairs, sft_target
    - responses is a non-empty list of strings
    - pairs is a list of 2-tuples with valid indices into responses
    - sft_target is a non-empty string

    Args:
        data: The dataset dictionary to validate.

    Returns:
        True if valid.

    Raises:
        ValueError: If the data does not conform to the canonical format,
            with a message describing the first violation found.
    """
    if not data:
        raise ValueError("Dataset is empty")

    for i, (prompt, entry) in enumerate(data.items()):
        entry_keys = set(entry.keys())
        if entry_keys != REQUIRED_KEYS:
            raise ValueError(
                f"Entry {i} (prompt={prompt[:60]!r}...) has keys {entry_keys}, "
                f"expected {REQUIRED_KEYS}"
            )

        responses = entry["responses"]
        if not isinstance(responses, list) or len(responses) == 0:
            raise ValueError(
                f"Entry {i}: 'responses' must be a non-empty list, got {type(responses)}"
            )

        for j, resp in enumerate(responses):
            if not isinstance(resp, str):
                raise ValueError(
                    f"Entry {i}, response {j}: expected str, got {type(resp)}"
                )

        pairs = entry["pairs"]
        if not isinstance(pairs, list):
            raise ValueError(
                f"Entry {i}: 'pairs' must be a list, got {type(pairs)}"
            )

        n_responses = len(responses)
        for j, pair in enumerate(pairs):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    f"Entry {i}, pair {j}: expected a 2-tuple, got {pair!r}"
                )
            preferred, dispreferred = pair
            if not (0 <= preferred < n_responses and 0 <= dispreferred < n_responses):
                raise ValueError(
                    f"Entry {i}, pair {j}: indices ({preferred}, {dispreferred}) "
                    f"out of range for {n_responses} responses"
                )
            if preferred == dispreferred:
                raise ValueError(
                    f"Entry {i}, pair {j}: preferred and dispreferred indices "
                    f"are the same ({preferred})"
                )

        sft_target = entry["sft_target"]
        if not isinstance(sft_target, str) or len(sft_target) == 0:
            raise ValueError(
                f"Entry {i}: 'sft_target' must be a non-empty string"
            )

    logger.info(
        "Canonical format validation passed: %d prompts, %d total pairs",
        len(data),
        sum(len(entry["pairs"]) for entry in data.values()),
    )
    return True
