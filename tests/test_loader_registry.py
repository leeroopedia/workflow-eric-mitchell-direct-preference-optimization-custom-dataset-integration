"""Tests for the dataset loader registry."""

import pytest

from src.data.loader_registry import (
    _REGISTRY,
    get_dataset,
    list_datasets,
    register_dataset,
)


@pytest.fixture(autouse=True)
def clean_registry():
    """Save and restore registry state around each test."""
    saved = dict(_REGISTRY)
    yield
    _REGISTRY.clear()
    _REGISTRY.update(saved)


def _make_dummy_loader(n_prompts=2):
    """Create a dummy loader that returns valid canonical format data."""

    def loader(split, silent=False, cache_dir=None):
        data = {}
        for i in range(n_prompts):
            prompt = f"\n\nHuman: Question {i}\n\nAssistant:"
            data[prompt] = {
                "responses": [f" Answer A{i}", f" Answer B{i}"],
                "pairs": [(0, 1)],
                "sft_target": f" Answer A{i}",
            }
        return data

    return loader


class TestRegisterDataset:
    def test_direct_registration(self):
        loader = _make_dummy_loader()
        register_dataset("test_direct", loader)
        assert "test_direct" in _REGISTRY

    def test_decorator_registration(self):
        @register_dataset("test_deco")
        def my_loader(split, silent=False, cache_dir=None):
            return _make_dummy_loader()(split, silent, cache_dir)

        assert "test_deco" in _REGISTRY
        assert _REGISTRY["test_deco"] is my_loader


class TestGetDataset:
    def test_loads_registered_dataset(self):
        register_dataset("test_load", _make_dummy_loader())
        data = get_dataset("test_load", split="train")
        assert len(data) == 2
        for entry in data.values():
            assert set(entry.keys()) == {"responses", "pairs", "sft_target"}

    def test_unknown_dataset_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            get_dataset("nonexistent", split="train")


class TestListDatasets:
    def test_lists_registered(self):
        register_dataset("z_test", _make_dummy_loader())
        register_dataset("a_test", _make_dummy_loader())
        result = list_datasets()
        # Should be sorted
        a_idx = result.index("a_test")
        z_idx = result.index("z_test")
        assert a_idx < z_idx
