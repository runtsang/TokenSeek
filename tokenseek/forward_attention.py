# ============================================================================
# [TokenSeek] Instance-Aware Token Seeking: Forward Attention Score Extraction
# ============================================================================
# This script performs forward-pass inference on each training sample to
# extract attention scores from the last transformer layer. These per-sample
# attention maps are used for instance-aware token selection.
#
# New code added by the authors of this work (not in original TokenTune).
# ============================================================================
import argparse
import hashlib
import os
import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    default_data_collator,
)
from transformers.utils import logging

from prompter import Prompter

logging.set_verbosity_info()
logger = logging.get_logger("transformers")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_identifier(input_ids: torch.Tensor) -> str:
    """Generate a unique SHA256-based identifier for input_ids."""
    if input_ids.dim() > 1:
        input_ids = input_ids.flatten()
    input_str = ",".join(map(str, input_ids.tolist()))
    return hashlib.sha256(input_str.encode()).hexdigest()[:16]


def generate_train_data(args, tokenizer):
    """Load and preprocess the training dataset."""
    dataset = load_dataset(args.dataset_name_or_path)
    prompter = Prompter(
        tokenizer,
        args.max_length,
        args.prompt_template_name_or_path,
        args.add_eos_token,
    )

    len_before = len(dataset["train"])
    idx_to_keep = [
        idx
        for idx, s in enumerate(dataset["train"])
        if s["data_source"] not in ["airoboros", "leetcode_ne"]
    ]
    dataset["train"] = dataset["train"].select(indices=idx_to_keep)
    len_after = len(dataset["train"])
    logger.info(
        f"Filtered {len_before - len_after} examples by removing "
        f'"leetcode_ne" and "airoboros"'
    )

    train_data = dataset["train"].map(prompter.tokenize_and_format_input)
    return train_data


def extract_attention(args):
    """Extract last-layer attention scores for all training samples."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "right"

    if args.config == "original":
        config = AutoConfig.from_pretrained(args.model_name_or_path)
    else:
        config = AutoConfig.from_pretrained(args.config)
    config.output_attentions = True

    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        load_in_8bit=False,
        device_map="cuda:0",
        config=config,
    )
    model.eval()

    train_data = generate_train_data(args, tokenizer)
    logger.info(f"Total training samples: {len(train_data)}")

    # --- Extract attention scores ---
    all_attentions = {}
    for idx, sample in enumerate(train_data):
        batch = default_data_collator([sample])
        batch = {k: v.to(model.device) for k, v in batch.items()}

        with torch.no_grad():
            id_sample = generate_identifier(batch["input_ids"])
            outputs = model(**batch, output_attentions=True)
            # Average across attention heads from the last layer
            attentions = outputs.attentions[-1].mean(dim=1).squeeze(0)

        all_attentions[id_sample] = attentions.cpu()
        if idx % 1000 == 0:
            logger.info(f"Processing sample {idx}/{len(train_data)}")

    torch.save(all_attentions, args.output_path)
    logger.info(f"Saved attention scores to {args.output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract forward attention scores for instance-aware token selection"
    )
    parser.add_argument(
        "--model_name_or_path", type=str, required=True,
        help="HuggingFace model name or path",
    )
    parser.add_argument(
        "--config", type=str, default="original",
        help="Path to model config (use 'original' for default)",
    )
    parser.add_argument(
        "--dataset_name_or_path", type=str, default="garage-bAInd/Open-Platypus",
        help="Dataset name or path",
    )
    parser.add_argument(
        "--prompt_template_name_or_path", type=str,
        default="./tokentune/alpaca_template.json",
        help="Path to json prompt template",
    )
    parser.add_argument("--max_length", default=2048, type=int)
    parser.add_argument("--add_eos_token", action="store_true", default=False)
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Path to save attention scores (.pt file)",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)
    extract_attention(args)


if __name__ == "__main__":
    main()
