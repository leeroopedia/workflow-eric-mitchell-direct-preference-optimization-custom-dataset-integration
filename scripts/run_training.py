#!/usr/bin/env python3
"""
Run SFT or DPO training with a custom dataset.

This script provides a simplified entry point for training with custom
datasets integrated via the loader registry. It wraps the original DPO
codebase's training pipeline with a more user-friendly CLI.

Usage:
    # SFT validation with a built-in dataset
    python scripts/run_training.py --dataset hh --loss sft --model gpt2-large

    # SFT with a custom dataset
    python scripts/run_training.py --dataset my_dataset --loss sft

    # DPO training (requires SFT checkpoint)
    python scripts/run_training.py --dataset my_dataset --loss dpo --beta 0.1 \\
        --checkpoint /path/to/sft/policy.pt

    # Quick debug run (no wandb, small number of examples)
    python scripts/run_training.py --dataset hh --loss sft --debug --n-examples 100

Note:
    This script demonstrates the integration workflow. For production
    training, use the original DPO repository's train.py with Hydra:
        python train.py datasets=[my_dataset] loss=sft exp_name=my_exp
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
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
        "--dataset",
        type=str,
        required=True,
        help="Name of the dataset (must be registered in the loader registry)",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="sft",
        choices=["sft", "dpo", "ipo"],
        help="Loss function: sft for supervised fine-tuning, dpo/ipo for preference (default: sft)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt2-large",
        help="HuggingFace model name or path (default: gpt2-large)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO temperature parameter (only used with --loss dpo/ipo, default: 0.1)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to SFT checkpoint (required for DPO/IPO training)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size (default: 4)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-7,
        help="Learning rate (default: 5e-7)",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=None,
        help="Number of training examples (overrides n-epochs if set)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length (default: 512)",
    )
    parser.add_argument(
        "--max-prompt-length",
        type=int,
        default=256,
        help="Maximum prompt length (default: 256)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=".cache",
        help="Cache directory for models and datasets (default: .cache)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: disable wandb and use fewer examples",
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default=None,
        help="Experiment name (default: {dataset}_{loss}_run)",
    )
    args = parser.parse_args()

    # Validate arguments
    if args.loss in ("dpo", "ipo") and args.checkpoint is None:
        parser.error(
            f"--checkpoint is required for {args.loss} training. "
            f"First run SFT training and provide the resulting policy.pt path."
        )

    if args.exp_name is None:
        args.exp_name = f"{args.dataset}_{args.loss}_run"

    # Import heavy dependencies only after arg parsing
    import torch
    import transformers

    from src.data.batch_iterator import get_batch_iterator
    from src.data.loader_registry import list_datasets

    # Import built-in loaders
    import src.data.builtin_loaders  # noqa: F401

    logger.info("Available datasets: %s", list_datasets())
    logger.info("Configuration:")
    logger.info("  Dataset:    %s", args.dataset)
    logger.info("  Loss:       %s", args.loss)
    logger.info("  Model:      %s", args.model)
    logger.info("  Batch size: %d", args.batch_size)
    logger.info("  LR:         %s", args.lr)
    logger.info("  Max length: %d", args.max_length)
    logger.info("  Debug:      %s", args.debug)

    # Load tokenizer
    logger.info("Loading tokenizer from %s...", args.model)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model, cache_dir=args.cache_dir
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Test data loading with a few batches
    logger.info("Testing data pipeline...")
    n_test_examples = min(args.n_examples or args.batch_size * 5, args.batch_size * 5)
    test_iter = get_batch_iterator(
        names=[args.dataset],
        tokenizer=tokenizer,
        split="train",
        batch_size=args.batch_size,
        shuffle=False,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        sft_mode=(args.loss == "sft"),
        n_examples=n_test_examples,
        silent=False,
        cache_dir=args.cache_dir,
    )

    batch_count = 0
    for batch in test_iter:
        batch_count += 1
        if batch_count == 1:
            logger.info("First batch keys: %s", list(batch.keys()))
            for k, v in batch.items():
                if hasattr(v, "shape"):
                    logger.info("  %s: shape=%s, dtype=%s", k, v.shape, v.dtype)
                elif isinstance(v, list):
                    logger.info("  %s: list of %d items", k, len(v))

    logger.info("Data pipeline test passed: %d batches generated", batch_count)

    # Load model
    logger.info("Loading model %s...", args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float32,
    )

    # Disable dropout
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0

    model.to(device)
    logger.info("Model loaded on %s", device)

    # Load checkpoint if provided
    if args.checkpoint:
        logger.info("Loading checkpoint from %s...", args.checkpoint)
        state_dict = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state_dict["state"])
        logger.info(
            "Loaded checkpoint from step %d with metrics %s",
            state_dict["step_idx"],
            state_dict.get("metrics", {}),
        )

    # Setup optimizer and training
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / 151)
    )

    n_examples = args.n_examples
    n_epochs = args.n_epochs if n_examples is None else None
    if args.debug and n_examples is None:
        n_examples = min(100, args.batch_size * 25)
        n_epochs = None
        logger.info("Debug mode: limiting to %d examples", n_examples)

    # Create training iterator
    train_iter = get_batch_iterator(
        names=[args.dataset],
        tokenizer=tokenizer,
        split="train",
        batch_size=args.batch_size,
        shuffle=True,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        sft_mode=(args.loss == "sft"),
        n_epochs=n_epochs,
        n_examples=n_examples,
        silent=False,
        cache_dir=args.cache_dir,
    )

    # Training loop (simplified SFT only for demonstration)
    logger.info("Starting %s training...", args.loss.upper())
    model.train()
    example_counter = 0
    running_loss = 0.0
    log_interval = 10

    for batch_idx, batch in enumerate(train_iter):
        # Move batch to device
        batch_on_device = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_on_device[k] = v.to(device)
            else:
                batch_on_device[k] = v

        if args.loss == "sft":
            outputs = model(
                batch_on_device["chosen_input_ids"],
                attention_mask=batch_on_device["chosen_attention_mask"],
            )
            logits = outputs.logits.to(torch.float32)

            # Compute SFT loss (negative log-likelihood on response tokens)
            labels = batch_on_device["chosen_labels"]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            )
        else:
            logger.info(
                "DPO/IPO training loop is implemented in the full DPO repository. "
                "This script validates the data pipeline. Use the original train.py "
                "for full DPO training."
            )
            break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        running_loss += loss.item()
        example_counter += args.batch_size

        if (batch_idx + 1) % log_interval == 0:
            avg_loss = running_loss / log_interval
            logger.info(
                "Step %d | Examples: %d | Loss: %.4f",
                batch_idx + 1,
                example_counter,
                avg_loss,
            )
            running_loss = 0.0

    logger.info("Training completed! %d examples processed.", example_counter)
    logger.info(
        "Next steps:\n"
        "  1. For full training, use the original DPO repo's train.py with Hydra\n"
        "  2. For DPO after SFT: python train.py loss=dpo loss.beta=0.1 "
        "model.archive=/path/to/policy.pt datasets=[%s]",
        args.dataset,
    )


if __name__ == "__main__":
    main()
