"""
Built-in dataset loaders for the DPO training pipeline.

Provides loader functions for the three reference datasets:
    - Anthropic Helpful-Harmless (HH-RLHF)
    - Stanford Human Preferences (SHP)
    - StackExchange Preferences (SE)

These serve as reference implementations for writing custom loaders.
"""

import logging
from collections import defaultdict
from typing import Dict, List, Tuple, Union

import datasets
import tqdm

from src.data.loader_registry import register_dataset
from src.utils.text_processing import extract_anthropic_prompt, strip_html_tags

logger = logging.getLogger(__name__)


@register_dataset("hh")
def get_hh(
    split: str, silent: bool = False, cache_dir: str = None
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load the Anthropic Helpful-Harmless dataset from HuggingFace.

    The dataset contains pairs of chosen/rejected responses from a helpful
    and harmless AI assistant. Each row has a full conversation for both
    the chosen and rejected completions.

    Args:
        split: "train" or "test".
        silent: If True, suppress progress bars.
        cache_dir: Optional HuggingFace cache directory.

    Returns:
        Canonical format dictionary.
    """
    if not silent:
        print(f"Loading HH dataset ({split} split) from HuggingFace...")
    dataset = datasets.load_dataset("Anthropic/hh-rlhf", split=split, cache_dir=cache_dir)
    if not silent:
        print("done")

    def split_prompt_and_responses(ex):
        prompt = extract_anthropic_prompt(ex["chosen"])
        chosen_response = ex["chosen"][len(prompt):]
        rejected_response = ex["rejected"][len(prompt):]
        return prompt, chosen_response, rejected_response

    data = defaultdict(lambda: defaultdict(list))
    for row in tqdm.tqdm(dataset, desc="Processing HH", disable=silent):
        prompt, chosen, rejected = split_prompt_and_responses(row)
        responses = [chosen, rejected]
        n_responses = len(data[prompt]["responses"])
        data[prompt]["pairs"].append((n_responses, n_responses + 1))
        data[prompt]["responses"].extend(responses)
        data[prompt]["sft_target"] = chosen

    return data


@register_dataset("shp")
def get_shp(
    split: str, silent: bool = False, cache_dir: str = None
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load the Stanford Human Preferences dataset from HuggingFace.

    Filters preference pairs to only keep those where the score ratio is
    at least 2, ensuring meaningful preference signal.

    Args:
        split: "train" or "test".
        silent: If True, suppress progress bars.
        cache_dir: Optional HuggingFace cache directory.

    Returns:
        Canonical format dictionary.
    """
    if not silent:
        print(f"Loading SHP dataset ({split} split) from HuggingFace...")
    dataset = datasets.load_dataset("stanfordnlp/SHP", split=split, cache_dir=cache_dir)
    if not silent:
        print("done")

    data = defaultdict(lambda: defaultdict(list))
    for row in tqdm.tqdm(dataset, desc="Processing SHP", disable=silent):
        prompt = "\n\nHuman: " + row["history"] + "\n\nAssistant:"
        responses = [" " + row["human_ref_A"], " " + row["human_ref_B"]]
        scores = [row["score_A"], row["score_B"]]
        if prompt in data:
            n_responses = len(data[prompt]["responses"])
        else:
            n_responses = 0
        score_ratio = max(scores[0] / scores[1], scores[1] / scores[0])
        if score_ratio < 2:
            continue

        data[prompt]["pairs"].append(
            (n_responses, n_responses + 1)
            if row["labels"] == 1
            else (n_responses + 1, n_responses)
        )
        data[prompt]["responses"].extend(responses)
        data[prompt]["scores"].extend(scores)

    for prompt in data:
        data[prompt]["sft_target"] = max(
            data[prompt]["responses"],
            key=lambda x: data[prompt]["scores"][data[prompt]["responses"].index(x)],
        )
        del data[prompt]["scores"]

    return data


@register_dataset("se")
def get_se(
    split: str, silent: bool = False, cache_dir: str = None
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load the StackExchange dataset from HuggingFace.

    HTML tags are stripped from responses (except <code> tags). Preference
    pairs are generated from all answer combinations using pm_score.

    Args:
        split: "train" or "test".
        silent: If True, suppress progress bars.
        cache_dir: Optional HuggingFace cache directory.

    Returns:
        Canonical format dictionary.
    """
    if not silent:
        print(f"Loading SE dataset ({split} split) from HuggingFace...")
    dataset = datasets.load_dataset(
        "HuggingFaceH4/stack-exchange-preferences", cache_dir=cache_dir
    )["train"]
    if not silent:
        print("done")

    # Shuffle and create train/test split (1% test)
    dataset = dataset.shuffle(seed=42)
    if split == "test":
        dataset = dataset.select(range(int(len(dataset) * 0.01)))
    else:
        dataset = dataset.select(range(int(len(dataset) * 0.01), len(dataset)))

    def strip_html(x):
        x["question"] = strip_html_tags(x["question"])
        for a in x["answers"]:
            a["text"] = strip_html_tags(a["text"])
        return x

    dataset = dataset.map(strip_html, num_proc=64)

    data = defaultdict(dict)
    for row in tqdm.tqdm(dataset, desc="Processing SE", disable=silent):
        prompt = "\n\nHuman: " + row["question"] + "\n\nAssistant:"
        responses = [" " + a["text"] for a in row["answers"]]
        scores = [a["pm_score"] for a in row["answers"]]

        pairs = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                pairs.append((i, j) if scores[i] > scores[j] else (j, i))

        data[prompt]["responses"] = responses
        data[prompt]["pairs"] = pairs
        data[prompt]["sft_target"] = max(
            responses, key=lambda x: scores[responses.index(x)]
        )

    return data
