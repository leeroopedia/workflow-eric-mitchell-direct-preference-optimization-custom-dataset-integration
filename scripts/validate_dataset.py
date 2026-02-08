#!/usr/bin/env python3
"""
Validate a custom dataset's conformance to the DPO canonical format.

Loads the specified dataset, validates its structure, prints summary
statistics, and optionally inspects individual samples.

Usage:
    python scripts/validate_dataset.py --dataset hh
    python scripts/validate_dataset.py --dataset hh --split test --samples 5
    python scripts/validate_dataset.py --dataset my_dataset --verbose
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.canonical_format import validate_canonical_format
from src.data.loader_registry import get_dataset, list_datasets

# Import built-in loaders to register them
import src.data.builtin_loaders  # noqa: F401

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def print_dataset_stats(data: dict) -> None:
    """Print summary statistics for a loaded dataset."""
    n_prompts = len(data)
    n_pairs = sum(len(entry["pairs"]) for entry in data.values())
    n_responses = sum(len(entry["responses"]) for entry in data.values())

    avg_pairs = n_pairs / n_prompts if n_prompts else 0
    avg_responses = n_responses / n_prompts if n_prompts else 0

    prompt_lengths = [len(p) for p in data.keys()]
    response_lengths = [
        len(r) for entry in data.values() for r in entry["responses"]
    ]

    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    print(f"  Total prompts:          {n_prompts:,}")
    print(f"  Total preference pairs: {n_pairs:,}")
    print(f"  Total responses:        {n_responses:,}")
    print(f"  Avg pairs per prompt:   {avg_pairs:.1f}")
    print(f"  Avg responses/prompt:   {avg_responses:.1f}")
    print(f"  Prompt length (chars):  min={min(prompt_lengths)}, "
          f"max={max(prompt_lengths)}, avg={sum(prompt_lengths)/len(prompt_lengths):.0f}")
    print(f"  Response length (chars): min={min(response_lengths)}, "
          f"max={max(response_lengths)}, avg={sum(response_lengths)/len(response_lengths):.0f}")
    print("=" * 60)


def print_samples(data: dict, n_samples: int = 3) -> None:
    """Print a few sample entries from the dataset."""
    print(f"\nSample entries (showing {n_samples}):")
    print("-" * 60)

    for i, (prompt, entry) in enumerate(data.items()):
        if i >= n_samples:
            break

        print(f"\n--- Sample {i + 1} ---")
        print(f"Prompt (first 200 chars): {prompt[:200]!r}")
        print(f"Number of responses: {len(entry['responses'])}")
        print(f"Number of pairs: {len(entry['pairs'])}")
        print(f"Pairs: {entry['pairs'][:5]}{'...' if len(entry['pairs']) > 5 else ''}")
        print(f"SFT target (first 200 chars): {entry['sft_target'][:200]!r}")

        for j, resp in enumerate(entry["responses"][:2]):
            print(f"Response {j} (first 150 chars): {resp[:150]!r}")

    print("-" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Name of the dataset to validate (e.g., hh, shp, se, or your custom name)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Which split to load (default: test, usually smaller)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of sample entries to display (default: 3)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory for downloaded datasets",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output with detailed validation",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        dest="list_datasets",
        help="List all registered datasets and exit",
    )
    args = parser.parse_args()

    if args.list_datasets:
        registered = list_datasets()
        print("Registered datasets:")
        for name in registered:
            print(f"  - {name}")
        return

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Available datasets: %s", list_datasets())
    logger.info("Loading dataset '%s' (split=%s)...", args.dataset, args.split)

    try:
        data = get_dataset(
            args.dataset, split=args.split, silent=False, cache_dir=args.cache_dir
        )
    except ValueError as e:
        logger.error("Failed to load dataset: %s", e)
        sys.exit(1)

    # Validate canonical format
    logger.info("Validating canonical format...")
    try:
        validate_canonical_format(data)
        print("\nValidation: PASSED")
    except ValueError as e:
        print(f"\nValidation: FAILED - {e}")
        sys.exit(1)

    # Print statistics and samples
    print_dataset_stats(data)
    print_samples(data, n_samples=args.samples)

    print("\nDataset is ready for training!")
    print(f"  SFT:  python scripts/run_training.py --dataset {args.dataset} --loss sft")
    print(f"  DPO:  python scripts/run_training.py --dataset {args.dataset} --loss dpo --beta 0.1")


if __name__ == "__main__":
    main()
