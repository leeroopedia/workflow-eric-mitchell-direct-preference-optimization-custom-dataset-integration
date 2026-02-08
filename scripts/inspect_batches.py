#!/usr/bin/env python3
"""
Inspect tokenized batches from a dataset to verify the data pipeline.

Loads a dataset, tokenizes it, and prints detailed information about the
first few batches. Useful for debugging tokenization and data formatting
issues before running training.

Usage:
    python scripts/inspect_batches.py --dataset hh --n-batches 2
    python scripts/inspect_batches.py --dataset my_dataset --sft-mode
    python scripts/inspect_batches.py --dataset hh --decode
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", type=str, required=True, help="Dataset name",
    )
    parser.add_argument(
        "--model", type=str, default="gpt2-large", help="Tokenizer model (default: gpt2-large)",
    )
    parser.add_argument(
        "--n-batches", type=int, default=2, help="Number of batches to inspect (default: 2)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2, help="Batch size (default: 2)",
    )
    parser.add_argument(
        "--max-length", type=int, default=512, help="Max sequence length (default: 512)",
    )
    parser.add_argument(
        "--sft-mode", action="store_true", help="Use SFT mode (no rejected responses)",
    )
    parser.add_argument(
        "--decode", action="store_true", help="Decode and print token sequences",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=".cache", help="Cache directory",
    )
    args = parser.parse_args()

    import transformers

    from src.data.batch_iterator import get_batch_iterator
    import src.data.builtin_loaders  # noqa: F401

    logger.info("Loading tokenizer from %s...", args.model)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model, cache_dir=args.cache_dir
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    n_examples = args.n_batches * args.batch_size
    batch_iter = get_batch_iterator(
        names=[args.dataset],
        tokenizer=tokenizer,
        split="test",
        batch_size=args.batch_size,
        shuffle=False,
        max_length=args.max_length,
        max_prompt_length=args.max_length // 2,
        sft_mode=args.sft_mode,
        n_examples=n_examples,
        silent=False,
        cache_dir=args.cache_dir,
    )

    for batch_idx, batch in enumerate(batch_iter):
        print(f"\n{'='*60}")
        print(f"Batch {batch_idx + 1}")
        print(f"{'='*60}")

        for k, v in sorted(batch.items()):
            if hasattr(v, "shape"):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
            elif isinstance(v, list):
                print(f"  {k}: list[{len(v)}]")

        # Show text fields
        if "prompt" in batch:
            for i, prompt in enumerate(batch["prompt"][:2]):
                print(f"\n  --- Example {i} ---")
                print(f"  Prompt: {prompt[:200]!r}...")

        if args.decode and "chosen_input_ids" in batch:
            for i in range(min(2, batch["chosen_input_ids"].shape[0])):
                ids = batch["chosen_input_ids"][i]
                mask = ids != tokenizer.pad_token_id
                decoded = tokenizer.decode(ids[mask])
                print(f"\n  Decoded chosen[{i}] (first 300 chars): {decoded[:300]!r}")

                if "chosen_labels" in batch:
                    labels = batch["chosen_labels"][i]
                    response_mask = labels != -100
                    if response_mask.any():
                        response_ids = ids[response_mask]
                        decoded_resp = tokenizer.decode(response_ids)
                        print(f"  Decoded response[{i}] (first 200 chars): {decoded_resp[:200]!r}")

        if batch_idx + 1 >= args.n_batches:
            break

    print(f"\nInspected {batch_idx + 1} batches successfully.")


if __name__ == "__main__":
    main()
