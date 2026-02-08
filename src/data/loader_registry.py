"""
Dataset loader registry for the DPO training pipeline.

This module provides a dispatcher that routes dataset names to their loader
functions. It mirrors the `get_dataset` function in the original DPO codebase
(preference_datasets.py) and adds support for registering custom loaders.

Built-in datasets:
    - "hh": Anthropic Helpful-Harmless (HH-RLHF)
    - "shp": Stanford Human Preferences
    - "se": StackExchange Preferences

To add a custom dataset, either:
    1. Use the @register_dataset decorator on your loader function, or
    2. Call register_dataset(name, loader_fn) directly.
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple, Union

from src.data.canonical_format import validate_canonical_format

logger = logging.getLogger(__name__)

# Type alias for a dataset loader function
DatasetLoader = Callable[
    [str, bool, Optional[str]],
    Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]],
]

# Registry mapping dataset names to loader functions
_REGISTRY: Dict[str, DatasetLoader] = {}


def register_dataset(
    name: str, loader_fn: Optional[DatasetLoader] = None
) -> Union[DatasetLoader, Callable[[DatasetLoader], DatasetLoader]]:
    """Register a dataset loader function.

    Can be used as a decorator or called directly:

        # As a decorator
        @register_dataset("my_dataset")
        def get_my_dataset(split, silent=False, cache_dir=None):
            ...

        # Direct registration
        register_dataset("my_dataset", get_my_dataset)

    Args:
        name: The dataset name used to reference it in training commands
            (e.g., datasets=[my_dataset]).
        loader_fn: The loader function. If None, returns a decorator.

    Returns:
        The loader function (or a decorator that registers and returns it).
    """
    if loader_fn is not None:
        _REGISTRY[name] = loader_fn
        logger.info("Registered dataset loader: %s", name)
        return loader_fn

    # Used as a decorator
    def decorator(fn: DatasetLoader) -> DatasetLoader:
        _REGISTRY[name] = fn
        logger.info("Registered dataset loader: %s", name)
        return fn

    return decorator


def get_dataset(
    name: str,
    split: str,
    silent: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load a dataset by name through the registry.

    This is the main entry point for the training pipeline to load datasets.
    It dispatches to the appropriate loader function and validates the output
    conforms to the canonical format.

    Args:
        name: Dataset identifier (must be registered).
        split: Which data split to load ("train" or "test").
        silent: If True, suppress progress bars and verbose output.
        cache_dir: Optional directory for caching downloaded data.

    Returns:
        A dictionary in canonical format mapping prompts to their responses,
        preference pairs, and SFT targets.

    Raises:
        ValueError: If the dataset name is not registered or if the loaded
            data does not conform to the canonical format.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys())) or "(none)"
        raise ValueError(
            f"Unknown dataset '{name}'. Available datasets: {available}. "
            f"Register a new dataset with @register_dataset('{name}')."
        )

    loader_fn = _REGISTRY[name]
    logger.info("Loading dataset '%s' (split=%s)", name, split)
    data = loader_fn(split, silent=silent, cache_dir=cache_dir)

    # Validate canonical format (same assertion as original codebase)
    assert set(list(data.values())[0].keys()) == {"responses", "pairs", "sft_target"}, (
        f"Unexpected keys in dataset '{name}': "
        f"{list(list(data.values())[0].keys())}"
    )

    logger.info(
        "Loaded dataset '%s': %d prompts", name, len(data)
    )
    return data


def list_datasets() -> List[str]:
    """Return a sorted list of all registered dataset names.

    Returns:
        List of dataset name strings.
    """
    return sorted(_REGISTRY.keys())
