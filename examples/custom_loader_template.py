"""
Template for implementing a custom dataset loader.

This file provides a complete, annotated template for adding a new preference
dataset to the DPO training pipeline. Copy this file and fill in the
implementation details for your dataset.

Usage:
    1. Copy this file to examples/my_dataset_loader.py (or src/data/)
    2. Implement the load and conversion logic
    3. Import it before training to auto-register via the decorator
    4. Run: python scripts/validate_dataset.py --dataset my_dataset
"""

from collections import defaultdict
from typing import Dict, List, Tuple, Union

import datasets
import tqdm

from src.data.canonical_format import format_prompt, format_response
from src.data.loader_registry import register_dataset


@register_dataset("my_dataset")
def get_my_dataset(
    split: str, silent: bool = False, cache_dir: str = None
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load a custom preference dataset and convert to canonical format.

    Replace this docstring with a description of your dataset, its source,
    and any preprocessing applied.

    Args:
        split: "train" or "test".
        silent: If True, suppress progress bars and print statements.
        cache_dir: Optional directory for caching downloaded data.

    Returns:
        Dictionary mapping prompt strings to inner dicts with keys:
        - "responses": List[str] of all response texts
        - "pairs": List[Tuple[int, int]] of (preferred_idx, dispreferred_idx)
        - "sft_target": str, the best response for SFT training
    """
    # =========================================================================
    # Step 1: Load raw data
    # =========================================================================
    # Option A: From HuggingFace Hub
    if not silent:
        print(f"Loading my_dataset ({split} split)...")
    # dataset = datasets.load_dataset("org/my-dataset", split=split, cache_dir=cache_dir)

    # Option B: From local files
    # dataset = datasets.load_dataset("json", data_files={"train": "data/train.jsonl", "test": "data/test.jsonl"}, split=split)

    # Option C: From CSV
    # dataset = datasets.load_dataset("csv", data_files="data/preferences.csv", split=split)

    # --- PLACEHOLDER: Replace with your actual data loading ---
    # For this template, we create a small synthetic dataset
    raw_data = [
        {
            "question": "What is direct preference optimization?",
            "responses": [
                "DPO is a method for training language models from human preferences without reinforcement learning.",
                "DPO stands for something related to AI.",
            ],
            "preferred_idx": 0,
            "dispreferred_idx": 1,
        },
        {
            "question": "How does DPO differ from RLHF?",
            "responses": [
                "DPO optimizes a closed-form objective derived from the same preference model as RLHF, but without fitting a reward model or using RL.",
                "They are basically the same thing.",
            ],
            "preferred_idx": 0,
            "dispreferred_idx": 1,
        },
    ]

    # =========================================================================
    # Step 2: Convert to canonical format
    # =========================================================================
    data = defaultdict(lambda: defaultdict(list))

    for row in tqdm.tqdm(raw_data, desc="Processing my_dataset", disable=silent):
        # Format the prompt using the canonical template
        prompt = format_prompt(row["question"])

        # Format responses with space prefix
        responses = [format_response(r) for r in row["responses"]]

        # Track response indices for this prompt
        n_existing = len(data[prompt]["responses"])

        # Add preference pair (indices are relative to the full responses list)
        preferred = n_existing + row["preferred_idx"]
        dispreferred = n_existing + row["dispreferred_idx"]
        data[prompt]["pairs"].append((preferred, dispreferred))

        # Add responses
        data[prompt]["responses"].extend(responses)

        # Set SFT target to the preferred response
        data[prompt]["sft_target"] = responses[row["preferred_idx"]]

    if not silent:
        print(f"Loaded {len(data)} prompts from my_dataset")

    return data


# =============================================================================
# Alternative patterns for different data formats
# =============================================================================

# --- Pattern: Score-based pairs (like StackExchange) ---
#
# If your data has numeric scores instead of explicit pairs:
#
#   scores = [row["score_a"], row["score_b"], row["score_c"]]
#   responses = [row["answer_a"], row["answer_b"], row["answer_c"]]
#
#   pairs = []
#   for i in range(len(responses)):
#       for j in range(i + 1, len(responses)):
#           pairs.append((i, j) if scores[i] > scores[j] else (j, i))
#
#   data[prompt]["pairs"] = pairs
#   data[prompt]["sft_target"] = responses[scores.index(max(scores))]

# --- Pattern: Binary preference (like Anthropic HH) ---
#
# If your data has chosen/rejected pairs:
#
#   chosen = format_response(row["chosen"])
#   rejected = format_response(row["rejected"])
#   n = len(data[prompt]["responses"])
#   data[prompt]["pairs"].append((n, n + 1))
#   data[prompt]["responses"].extend([chosen, rejected])
#   data[prompt]["sft_target"] = chosen

# --- Pattern: Filtered by score ratio (like SHP) ---
#
# If you want to filter weak preferences:
#
#   score_ratio = max(score_a / score_b, score_b / score_a)
#   if score_ratio < 2.0:
#       continue  # Skip pairs with weak preference signal
