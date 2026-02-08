"""
Example: Loading a custom preference dataset from JSONL files.

Demonstrates how to implement a loader for a local JSONL dataset where
each line contains a prompt with a chosen and rejected response.

Expected JSONL format (one object per line):
    {"prompt": "What is AI?", "chosen": "AI is ...", "rejected": "AI means ..."}

Usage:
    1. Place your data files at data/train.jsonl and data/test.jsonl
    2. Import this module before training
    3. Run: python scripts/validate_dataset.py --dataset jsonl_example
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import tqdm

from src.data.canonical_format import format_prompt, format_response
from src.data.loader_registry import register_dataset

logger = logging.getLogger(__name__)


@register_dataset("jsonl_example")
def get_jsonl_dataset(
    split: str,
    silent: bool = False,
    cache_dir: Optional[str] = None,
    data_dir: str = "data",
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load a preference dataset from local JSONL files.

    Args:
        split: "train" or "test".
        silent: If True, suppress progress output.
        cache_dir: Unused (for API compatibility).
        data_dir: Directory containing train.jsonl and test.jsonl.

    Returns:
        Canonical format dictionary.
    """
    filepath = Path(data_dir) / f"{split}.jsonl"
    if not filepath.exists():
        raise FileNotFoundError(
            f"Data file not found: {filepath}. "
            f"Create {data_dir}/train.jsonl and {data_dir}/test.jsonl "
            f"with one JSON object per line."
        )

    if not silent:
        print(f"Loading JSONL dataset from {filepath}...")

    rows = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    data = defaultdict(lambda: defaultdict(list))
    for row in tqdm.tqdm(rows, desc="Processing JSONL", disable=silent):
        prompt = format_prompt(row["prompt"])
        chosen = format_response(row["chosen"])
        rejected = format_response(row["rejected"])

        n_existing = len(data[prompt]["responses"])
        data[prompt]["pairs"].append((n_existing, n_existing + 1))
        data[prompt]["responses"].extend([chosen, rejected])
        data[prompt]["sft_target"] = chosen

    if not silent:
        print(f"Loaded {len(data)} prompts from {filepath}")

    return data
