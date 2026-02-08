"""
Batch iterator for preference datasets.

Provides the get_batch_iterator function that yields tokenized batches
from one or more named datasets, handling shuffling, epoch management,
and SFT/DPO mode switching.
"""

import logging
import random
from typing import Dict, Iterator, List, Optional

import datasets
import numpy as np

from src.data.loader_registry import get_dataset
from src.utils.tokenization import get_collate_fn, tokenize_batch_element

logger = logging.getLogger(__name__)


class TemporarilySeededRandom:
    """Context manager to temporarily set random seeds and restore state on exit."""

    def __init__(self, seed: int):
        self.seed = seed
        self.stored_state = None
        self.stored_np_state = None

    def __enter__(self):
        self.stored_state = random.getstate()
        self.stored_np_state = np.random.get_state()
        random.seed(self.seed)
        np.random.seed(self.seed)

    def __exit__(self, exc_type, exc_value, traceback):
        random.setstate(self.stored_state)
        np.random.set_state(self.stored_np_state)


def get_batch_iterator(
    names: List[str],
    tokenizer,
    split: str = "train",
    batch_size: int = 1,
    shuffle: bool = True,
    max_length: int = 512,
    max_prompt_length: int = 128,
    sft_mode: bool = False,
    n_epochs: Optional[int] = None,
    n_examples: Optional[int] = None,
    seed: int = 0,
    silent: bool = False,
    cache_dir: Optional[str] = None,
) -> Iterator[Dict]:
    """Get an iterator over tokenized batches from one or more preference datasets.

    Stops after n_epochs or n_examples, whichever comes first.

    In SFT mode, only the sft_target is used (as both chosen and rejected),
    and rejected keys are filtered out. In DPO mode, all preference pairs
    are iterated over.

    Args:
        names: Names of datasets to use (must be registered).
        tokenizer: HuggingFace tokenizer instance.
        split: Data split ("train" or "test").
        batch_size: Number of examples per batch.
        shuffle: Whether to shuffle data after each epoch.
        max_length: Maximum combined prompt + response token length.
        max_prompt_length: Maximum prompt token length.
        sft_mode: If True, use SFT targets only (no rejected responses).
        n_epochs: Number of epochs. Must specify this or n_examples.
        n_examples: Number of examples. Must specify this or n_epochs.
        seed: Random seed for shuffling.
        silent: If True, suppress progress output.
        cache_dir: Optional cache directory for datasets.

    Yields:
        Batches as dictionaries of padded PyTorch tensors.
    """
    assert n_epochs is not None or n_examples is not None, (
        "Must specify either n_epochs or n_examples"
    )
    if silent:
        datasets.logging.disable_progress_bar()
        datasets.logging.set_verbosity_error()

    with TemporarilySeededRandom(seed):
        permutation_seeds = iter(np.random.randint(0, 2**32, size=1000000))
        flat_data = []
        for name in names:
            truncation_mode = "keep_end" if name == "hh" else "keep_start"
            for prompt, data in get_dataset(
                name, split, silent=silent, cache_dir=cache_dir
            ).items():
                flat_data.append(
                    (prompt, data["responses"], data["pairs"], data["sft_target"], truncation_mode)
                )

    collate_fn = get_collate_fn(tokenizer)

    epoch_idx = 0
    example_idx = 0
    done = False
    while True:
        if n_epochs is not None and epoch_idx >= n_epochs:
            if not silent:
                print(f"Finished generating {n_epochs} epochs on {split} split")
            break
        if shuffle:
            with TemporarilySeededRandom(next(permutation_seeds)):
                random.shuffle(flat_data)

        batch = []
        for prompt, responses, pairs, sft_target, truncation_mode in flat_data:
            if done:
                break
            if sft_mode:
                batch_element = tokenize_batch_element(
                    prompt, sft_target, sft_target, truncation_mode,
                    tokenizer, max_length, max_prompt_length,
                )
                batch_element = {
                    k: v for k, v in batch_element.items() if "rejected" not in k
                }
                batch.append(batch_element)
                example_idx += 1
                if len(batch) == batch_size:
                    yield collate_fn(batch)
                    if n_examples is not None and example_idx >= n_examples:
                        if not silent:
                            print(
                                f"Finished generating {n_examples} examples "
                                f"on {split} split"
                            )
                        done = True
                    batch = []
            else:
                for p in pairs:
                    if done:
                        break
                    batch_element = tokenize_batch_element(
                        prompt, responses[p[0]], responses[p[1]],
                        truncation_mode, tokenizer, max_length, max_prompt_length,
                    )
                    batch.append(batch_element)
                    example_idx += 1
                    if len(batch) == batch_size:
                        yield collate_fn(batch)
                        if n_examples is not None and example_idx >= n_examples:
                            if not silent:
                                print(
                                    f"Finished generating {n_examples} examples "
                                    f"on {split} split"
                                )
                            done = True
                        batch = []
        if done:
            break

        epoch_idx += 1
