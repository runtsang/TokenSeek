# ============================================================================
# [TokenSeek] Instance-Aware Token Seeking: Backward Gradient Extraction
# ============================================================================
# This script runs a forward+backward pass over the training data WITHOUT
# updating model weights. It captures per-token gradient magnitudes from the
# last transformer layer, which serve as importance signals for token selection.
#
# New code added by the authors of this work (not in original TokenTune).
# ============================================================================
import argparse
import hashlib
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from datasets import load_dataset
from torch.optim import AdamW as _TorchAdamW
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    default_data_collator,
    Trainer,
    TrainerCallback,
    TrainerState,
    TrainerControl,
    TrainingArguments,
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


# ============================================================================
# [TokenSeek] AdamW optimizer that skips parameter updates (gradient-only pass)
# ============================================================================
class AdamWNoUpdate(_TorchAdamW):
    """AdamW variant that runs forward+backward but skips parameter updates."""

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        return loss


# ============================================================================
# [TokenSeek] Callback to capture per-token gradients from the last layer
# ============================================================================
class ActivationGradientCaptureCallback(TrainerCallback):
    """Captures gradient magnitudes from the last transformer layer's output."""

    def __init__(self, output_dir: str, output_filename: str = "grads.pt"):
        self.gradients = {}
        self.output_dir = output_dir
        self.output_filename = output_filename
        self.hook_handle = None
        self.current_input_ids = None
        self.input_hook_handle = None
        os.makedirs(self.output_dir, exist_ok=True)

    def _capture_gradient_hook(self, module, grad_input, grad_output):
        if grad_input and grad_input[0] is not None:
            sample_id = generate_identifier(self.current_input_ids)
            # Sum across hidden dim to get per-token gradient magnitude
            self.gradients[sample_id] = grad_input[0][0].detach().cpu().sum(dim=-1)

    def _capture_input_hook(self, module, input, output):
        self.current_input_ids = input[0].detach().cpu()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.current_step = 0
        if model is not None:
            self._register_hooks(model)

    def _register_hooks(self, model):
        try:
            if hasattr(model, "model") and hasattr(model.model, "layers"):
                target_layer = model.model.layers[-1]
            elif hasattr(model, "base_model") and hasattr(model.base_model, "model"):
                target_layer = model.base_model.model.layers[-1]
            else:
                logger.warning("Could not find last transformer layer.")
                return

            self.hook_handle = target_layer.register_full_backward_hook(
                self._capture_gradient_hook
            )
            logger.info(f"Registered backward hook on {target_layer.__class__.__name__}")

            embedding_layer = (
                model.model.embed_tokens
                if hasattr(model, "model")
                else model.base_model.model.embed_tokens
            )
            self.input_hook_handle = embedding_layer.register_forward_hook(
                self._capture_input_hook
            )
        except Exception as e:
            logger.error(f"Failed to register hooks: {e}")

    def on_epoch_end(self, args, state, control, **kwargs):
        save_path = os.path.join(self.output_dir, self.output_filename)
        torch.save(self.gradients, save_path)
        logger.info(f"Saved {len(self.gradients)} gradient entries to {save_path}")
        self.gradients = {}

        if self.hook_handle:
            self.hook_handle.remove()
            self.hook_handle = None
        if self.input_hook_handle:
            self.input_hook_handle.remove()
            self.input_hook_handle = None


def main():
    parser = argparse.ArgumentParser(
        description="Extract per-token gradient scores for instance-aware token selection"
    )
    parser.add_argument("--model_name_or_path", required=True, type=str)
    parser.add_argument("--config", type=str, default="original")
    parser.add_argument("--dataset_name_or_path", type=str, required=True)
    parser.add_argument("--prompt_template_name_or_path", required=True, type=str)
    parser.add_argument("--global_batch_size", default=1, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)
    parser.add_argument("--num_epochs", default=1, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--max_length", default=2048, type=int)
    parser.add_argument("--model_save_path", type=str, default="./models/")
    parser.add_argument("--save_steps", default=100000, type=int)
    parser.add_argument("--save_total_limit", default=1, type=int)
    parser.add_argument("--add_eos_token", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_dir", type=str, default=".",
        help="Directory to save gradient scores",
    )
    parser.add_argument(
        "--output_filename", type=str, default="grads.pt",
        help="Filename for gradient scores",
    )

    args = parser.parse_args()
    set_seed(args.seed)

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
        device_map="auto",
        config=config,
    )

    # Freeze all parameters, then unfreeze only the last 2 layers
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last 2 layers based on model architecture
    for name, param in model.named_parameters():
        if hasattr(model.config, "num_hidden_layers"):
            n = model.config.num_hidden_layers
            if str(n - 1) in name or str(n - 2) in name:
                param.requires_grad = True

    torch.cuda.set_device(0)
    device_batch_size = args.global_batch_size // args.gradient_accumulation_steps

    dataset = load_dataset(args.dataset_name_or_path)
    prompter = Prompter(
        tokenizer, args.max_length, args.prompt_template_name_or_path, args.add_eos_token,
    )

    len_before = len(dataset["train"])
    idx_to_keep = [
        idx for idx, s in enumerate(dataset["train"])
        if s["data_source"] not in ["airoboros", "leetcode_ne"]
    ]
    dataset["train"] = dataset["train"].select(indices=idx_to_keep)
    logger.info(f"Filtered {len_before - len(dataset['train'])} examples")

    train_data = dataset["train"].map(prompter.tokenize_and_format_input)

    data_dir = (
        args.model_name_or_path.replace("/", "-") + "-"
        + args.dataset_name_or_path.replace("/", "-")
    )
    model_save_path = os.path.join(args.model_save_path, data_dir)

    training_args = TrainingArguments(
        output_dir=model_save_path,
        per_device_train_batch_size=device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_epochs,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        logging_steps=1000,
        bf16=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        tokenizer=tokenizer,
        optimizers=(AdamWNoUpdate(model.parameters()), None),
        data_collator=default_data_collator,
        callbacks=[
            ActivationGradientCaptureCallback(
                output_dir=args.output_dir,
                output_filename=args.output_filename,
            )
        ],
    )

    start = datetime.now()
    if torch.__version__ >= "2" and sys.platform != "win32":
        model = torch.compile(model)

    trainer.train()
    logger.info(f"Gradient extraction complete in: {datetime.now() - start}")


if __name__ == "__main__":
    main()
