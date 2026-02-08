# DPO Custom Dataset Integration

> Add your own preference dataset to the Direct Preference Optimization (DPO) training pipeline.

## Overview

### What is this?

This repository provides a structured workflow for integrating custom preference datasets into the [DPO training pipeline](https://github.com/eric-mitchell/direct-preference-optimization). It includes the canonical data format specification, a dataset loader registry, reference implementations for three built-in datasets, and validation tooling to verify your dataset works end-to-end before training.

### Why use this?

The original DPO codebase ships with three hardcoded datasets (Anthropic HH-RLHF, Stanford Human Preferences, StackExchange). Adding a new dataset requires understanding the internal data contract, implementing a loader that conforms to it, registering the loader in the dispatcher, and debugging tokenization issues. This repository extracts that process into documented, testable steps with clear entry points.

### When to use this?

Use this when you have preference data — human-labeled or model-generated — and want to train a language model using DPO. This applies if your data is not one of the three built-in datasets, whether it comes from a HuggingFace Hub dataset, local JSONL files, a database, or an API.

**Example use cases:**

- Training DPO on domain-specific preference data (medical, legal, coding)
- Integrating proprietary human annotation results into the DPO pipeline
- Using a new public preference dataset from HuggingFace Hub
- Combining multiple preference sources for multi-domain training

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (GPU recommended for training, CPU sufficient for validation)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-eric-mitchell-direct-preference-optimization-custom-dataset-integration.git
cd workflow-eric-mitchell-direct-preference-optimization-custom-dataset-integration
pip install -r requirements.txt
```

### Basic Usage

```bash
# Validate a built-in dataset to see the expected format
python scripts/validate_dataset.py --dataset hh --split test --samples 3

# Inspect tokenized batches
python scripts/inspect_batches.py --dataset hh --decode

# Run SFT training to verify the pipeline
python scripts/run_training.py --dataset hh --loss sft --debug
```

---

## Project Structure

```
.
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml              # Default training configuration
│   ├── loss/
│   │   ├── sft.yaml              # SFT loss config
│   │   └── dpo.yaml              # DPO loss config
│   └── model/
│       └── gpt2-large.yaml       # Model config for validation
├── src/
│   ├── data/
│   │   ├── canonical_format.py   # Format spec, validation, helpers
│   │   ├── loader_registry.py    # Dataset dispatcher & registration
│   │   ├── builtin_loaders.py    # HH, SHP, SE reference loaders
│   │   └── batch_iterator.py     # Tokenized batch generation
│   └── utils/
│       ├── tokenization.py       # Tokenization & collation
│       └── text_processing.py    # HTML stripping, prompt extraction
├── scripts/
│   ├── validate_dataset.py       # Validate dataset format & stats
│   ├── run_training.py           # SFT/DPO training entry point
│   └── inspect_batches.py        # Debug tokenized batches
├── examples/
│   ├── custom_loader_template.py # Annotated template to copy & fill in
│   └── jsonl_loader.py           # Example: loading from local JSONL files
└── tests/
    ├── test_canonical_format.py   # Format validation tests
    └── test_loader_registry.py    # Registry mechanism tests
```

**Why this structure?** The workflow is fundamentally a data engineering task — getting data from its source format into the specific contract the DPO trainer expects. The structure separates the format specification (`canonical_format.py`) from the loader mechanism (`loader_registry.py`), from the reference implementations (`builtin_loaders.py`), making it clear which file to modify for each step. Scripts provide standalone entry points for each phase of the integration process.

---

## Configuration

The `config/` directory provides YAML configuration files compatible with the original DPO repository's Hydra-based config system.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `datasets` | List of dataset names to train on | `[hh]` |
| `loss.name` | Loss function: `sft`, `dpo`, or `ipo` | `sft` |
| `loss.beta` | DPO temperature (lower = less deviation from reference) | `0.1` |
| `model.name_or_path` | HuggingFace model identifier | `gpt2-large` |
| `batch_size` | Training batch size | `4` |
| `max_length` | Max sequence length (prompt + response) | `512` |
| `max_prompt_length` | Max prompt length before truncation | `256` |
| `debug` | Disable wandb and checkpointing | `true` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Understand the Canonical Format

Every dataset must be converted to this structure:

```python
{
    "\n\nHuman: What is DPO?\n\nAssistant:": {
        "responses": [" DPO is a method for...", " I don't know."],
        "pairs": [(0, 1)],           # index 0 preferred over index 1
        "sft_target": " DPO is a method for..."  # best response for SFT
    },
    "\n\nHuman: How does it work?\n\nAssistant:": {
        ...
    }
}
```

Key conventions:
- **Prompts** follow `"\n\nHuman: {question}\n\nAssistant:"` format
- **Responses** are space-prefixed: `" This is the response"`
- **Pairs** are `(preferred_idx, dispreferred_idx)` tuples indexing into `responses`
- **sft_target** is the single best response used during SFT training

Run the validation script on a built-in dataset to see real examples:

```bash
python scripts/validate_dataset.py --dataset hh --samples 5
```

#### Step 2: Implement Your Loader

Copy the template and implement your data loading logic:

```bash
cp examples/custom_loader_template.py src/data/my_dataset.py
```

Edit `src/data/my_dataset.py`, replacing the placeholder code with your actual data loading. The key function signature:

```python
@register_dataset("my_dataset")
def get_my_dataset(split: str, silent: bool = False, cache_dir: str = None) -> dict:
    # Load raw data from your source
    # Convert to canonical format
    # Return the dictionary
    ...
```

See `src/data/builtin_loaders.py` for three complete reference implementations covering different data patterns:
- **HH** (binary chosen/rejected pairs)
- **SHP** (score-ratio filtered pairs)
- **SE** (all-pairs from numeric scores)

#### Step 3: Register and Validate

The `@register_dataset("my_dataset")` decorator handles registration automatically. Validate your dataset:

```bash
# Make sure to import your loader module
python -c "import src.data.my_dataset; from src.data.loader_registry import list_datasets; print(list_datasets())"

# Run validation
python scripts/validate_dataset.py --dataset my_dataset

# Inspect tokenized batches
python scripts/inspect_batches.py --dataset my_dataset --decode
```

#### Step 4: Train

Run SFT validation first with a small model:

```bash
# Quick SFT validation
python scripts/run_training.py --dataset my_dataset --loss sft --debug

# Full SFT training (with the original DPO repo)
python train.py datasets=[my_dataset] loss=sft exp_name=my_sft model=gpt2-large

# DPO training (after SFT)
python train.py datasets=[my_dataset] loss=dpo loss.beta=0.1 \
    model.archive=/path/to/sft/policy.pt exp_name=my_dpo
```

### Advanced Options

**Combining datasets:**
```bash
python scripts/run_training.py --dataset hh  # single dataset
# For multi-dataset training, use the original train.py:
python train.py datasets=[hh,my_dataset] loss=sft exp_name=combined
```

**Truncation modes:** The batch iterator uses `keep_end` truncation for the `hh` dataset (to preserve the most recent conversation turn) and `keep_start` for all others. If your dataset has multi-turn conversations where the last turn is most important, you may want to adjust this in `batch_iterator.py`.

**Score-based pair generation:** If your data has numeric quality scores rather than explicit pairs, see the StackExchange loader (`get_se`) for generating all pairwise comparisons, or the SHP loader (`get_shp`) for filtering by score ratio.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adding a New Built-in Loader

1. Implement the loader in `src/data/builtin_loaders.py` or a new file under `src/data/`
2. Use the `@register_dataset("name")` decorator
3. Add tests in `tests/`
4. Import the module in `src/data/__init__.py` if it should be auto-loaded

---

## References

- [Direct Preference Optimization (DPO) Repository](https://github.com/eric-mitchell/direct-preference-optimization) — Original implementation
- [DPO Paper](https://arxiv.org/abs/2305.18290) — Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (NeurIPS 2023)
- [Anthropic HH-RLHF Dataset](https://huggingface.co/datasets/Anthropic/hh-rlhf)
- [Stanford Human Preferences Dataset](https://huggingface.co/datasets/stanfordnlp/SHP)
- [StackExchange Preferences Dataset](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences)

---

## License

This project is provided for educational and research purposes. The original DPO implementation is by Eric Mitchell et al. See the [original repository](https://github.com/eric-mitchell/direct-preference-optimization) for license details.
