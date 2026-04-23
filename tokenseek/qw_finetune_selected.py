# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# ============================================================================
# [TokenSeek] Fine-tuning with Instance-Aware Token Selection (Qwen2 models)
# ============================================================================
# Extended from TokenTune's finetune.py to support instance-aware token
# selection using pre-computed attention/gradient importance scores.
#
# Key additions over original TokenTune:
#   - DataCollatorWithPaddingForPrefix_Selected: uses pre-computed importance
#     scores to select the most informative tokens per instance
#   - --attention_map_path: path to pre-computed token importance scores
#   - --selected_methods: method for token selection ("attention")
#   - LoHa adapter support
#   - WandB logging integration
#   - GPU memory tracking callback
# ============================================================================
import argparse
import gc
import os
import random
import sys
from datetime import datetime

import numpy as np
import peft
import torch
import transformers
import wandb
from datasets import load_dataset
from peft import get_peft_model, LoraConfig, LoHaConfig, prepare_model_for_kbit_training
from peft.tuners.lora import LoraLayer
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    default_data_collator,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.utils import logging

# [TokenSeek] Import instance-aware token selection collator for Qwen2
from qw_tokentune import (
    DataCollatorWithPaddingForPrefix,
    DataCollatorWithPaddingForPrefix_Selected,
    Qwen2PrefixForCausalLM,
)
from prompter import Prompter

transformers.logging.set_verbosity_debug()
logger = logging.get_logger("transformers")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def log_config(args) -> None:
    logger.info("|{}|".format("=" * 123))
    logger.info("|{:^123}|".format("Configuration"))
    logger.info("|{}|".format("=" * 123))
    for arg in vars(args):
        logger.info("|{:>30} | {:^90}|".format(arg, str(getattr(args, arg))))
    logger.info("|{}|".format("=" * 123))


class GpuMemoryCallback(TrainerCallback):
    """Track GPU memory usage during training."""

    def __init__(self):
        self.max_reserved_memory_list = []

    def on_step_end(self, args, state, control, logs=None, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(0) / 1024**2
        reserved = torch.cuda.memory_reserved(0) / 1024**2
        max_reserved = torch.cuda.max_memory_reserved(0) / 1024**2
        self.max_reserved_memory_list.append(max_reserved)

        if state.is_local_process_zero:
            logger.info(
                "GPU memory: (Allocated) {:.0f}MB, (Reserved) {:.0f}MB, (Max) {:.0f}MB".format(
                    allocated, reserved, max_reserved
                )
            )
            wandb.log({
                "GPU Memory/Allocated (MB)": allocated,
                "GPU Memory/Reserved (MB)": reserved,
                "GPU Memory/Max (MB)": max_reserved,
            })
            torch.cuda.reset_peak_memory_stats()

    def on_train_end(self, args, state, control, **kwargs):
        if self.max_reserved_memory_list:
            max_val = max(self.max_reserved_memory_list)
            avg_val = sum(self.max_reserved_memory_list) / len(self.max_reserved_memory_list)
            logger.info(f"Final GPU memory - Max: {max_val:.0f}MB, Avg: {avg_val:.0f}MB")
            wandb.run.summary["Final_GPU_Memory/Max"] = max_val
            wandb.run.summary["Final_GPU_Memory/Average"] = avg_val


class WandbLossCallback(TrainerCallback):
    """Log training loss to WandB."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        wandb.log(
            {k: v for k, v in logs.items() if "loss" in k},
            step=state.global_step,
        )


def _load_config(args):
    """Load model config from pretrained or custom path."""
    if args.config == "original":
        return AutoConfig.from_pretrained(args.model_name_or_path)
    return AutoConfig.from_pretrained(args.config)


def fine_tune(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "right"
    logger.info(f"Token ids: BOS={tokenizer.bos_token_id}, EOS={tokenizer.eos_token_id}, PAD=0")

    config = _load_config(args)

    # --- Model loading ---
    if args.qlora and args.tokentune:
        compute_dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype,
        )
        # [TokenSeek] Set instance-aware selection config
        config.prefix_length = args.prefix_length
        config.selected_methods = args.selected_methods
        config.attention_map_path = args.attention_map_path
        config.use_cache = False
        model = Qwen2PrefixForCausalLM.from_pretrained(
            args.model_name_or_path, device_map="auto",
            quantization_config=quantization_config,
            torch_dtype=compute_dtype, config=config,
        )
        model.config.torch_dtype = compute_dtype

    elif args.qlora and not args.tokentune:
        compute_dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path, load_in_4bit=True, device_map="auto",
            quantization_config=quantization_config, torch_dtype=compute_dtype,
            config=config,
        )
        model.config.torch_dtype = compute_dtype

    elif args.tokentune:
        # [TokenSeek] Set instance-aware selection config
        config.prefix_length = args.prefix_length
        config.selected_methods = args.selected_methods
        config.attention_map_path = args.attention_map_path
        config.use_cache = False
        model = Qwen2PrefixForCausalLM.from_pretrained(
            args.model_name_or_path, torch_dtype=torch.bfloat16,
            load_in_8bit=False, device_map=0, config=config,
        )
    else:
        config.output_attentions = True
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path, torch_dtype=torch.bfloat16,
            load_in_8bit=False, device_map="auto", config=config,
        )

    # --- PEFT adapters ---
    if args.lora:
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules=args.lora_target_modules, bias="none", task_type="CAUSAL_LM",
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model.enable_input_require_grads()
        model = get_peft_model(model, lora_config)
        if args.qlora:
            for name, module in model.named_modules():
                if isinstance(module, LoraLayer) and args.bf16:
                    module = module.to(torch.bfloat16)
                if "norm" in name:
                    module = module.to(torch.float32)
                if ("lm_head" in name or "embed_tokens" in name) and hasattr(module, "weight"):
                    if args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)
        model.print_trainable_parameters()

    elif args.loha:
        # [TokenSeek] LoHa adapter support
        loha_config = LoHaConfig(target_modules=args.lora_target_modules, task_type="CAUSAL_LM")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model.enable_input_require_grads()
        model = get_peft_model(model, loha_config)
        model.print_trainable_parameters()

    torch.cuda.set_device(0)
    device_batch_size = args.global_batch_size // args.gradient_accumulation_steps

    # --- Data ---
    dataset = load_dataset(args.dataset_name_or_path)
    prompter = Prompter(tokenizer, args.max_length, args.prompt_template_name_or_path, args.add_eos_token)

    len_before = len(dataset["train"])
    idx_to_keep = [
        idx for idx, s in enumerate(dataset["train"])
        if s["data_source"] not in ["airoboros", "leetcode_ne"]
    ]
    dataset["train"] = dataset["train"].select(indices=idx_to_keep)
    logger.info(f"Filtered {len_before - len(dataset['train'])} examples")

    train_data = dataset["train"].shuffle().map(prompter.tokenize_and_format_input)

    # [TokenSeek] Instance-aware token selection collator
    data_collator_prefix = DataCollatorWithPaddingForPrefix_Selected(
        tokenizer,
        prefix_length=args.prefix_length,
        selected_methods=args.selected_methods,
        attention_map_path=args.attention_map_path,
        max_length=args.max_length,
    )

    # --- Run name ---
    data_dir = args.model_name_or_path.replace("/", "-") + "-" + args.dataset_name_or_path.replace("/", "-")
    if args.lora:
        data_dir += "-lora"
    if args.qlora:
        data_dir += "-qlora"
    if args.loha:
        data_dir += "-loha"
    if args.tokentune:
        pl = str(int(args.prefix_length)) if args.prefix_length.is_integer() else str(args.prefix_length)
        data_dir += f"-tokentune-s{pl}"

    wandb.init(project="TokenSeek", name=data_dir)
    wandb.config.update(args)
    model_save_path = os.path.join(args.model_save_path, data_dir)

    training_args = TrainingArguments(
        output_dir=model_save_path,
        per_device_train_batch_size=device_batch_size,
        per_device_eval_batch_size=device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        optim="adamw_torch",
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_epochs,
        warmup_steps=args.warmup_steps,
        evaluation_strategy="no",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        lr_scheduler_type=args.lr_scheduler_type,
        report_to="none",
        logging_strategy="steps",
        logging_steps=1,
        bf16=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        tokenizer=tokenizer,
        data_collator=data_collator_prefix if args.tokentune else default_data_collator,
        callbacks=[GpuMemoryCallback, WandbLossCallback],
    )

    n_params = sum([np.prod(p.size()) for p in model.parameters()])
    logger.info(f"Model has {n_params:,} parameters")
    start = datetime.now()

    if torch.__version__ >= "2" and sys.platform != "win32":
        model = torch.compile(model)

    train_output = trainer.train()

    final_loss = train_output.metrics.get("train_loss")
    if final_loss is not None:
        wandb.log({"final_train_loss": final_loss}, step=trainer.state.global_step)

    os.makedirs(model_save_path, exist_ok=True)
    if args.loha:
        model = model.merge_and_unload()
    model.save_pretrained(model_save_path)
    tokenizer.save_pretrained(model_save_path)

    logger.info(f"Training complete in: {datetime.now() - start}")
    wandb.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--global_batch_size", default=128, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=0, type=int)
    parser.add_argument("--num_epochs", default=1, type=int)
    parser.add_argument("--learning_rate", default=1.5e-4, type=float)
    parser.add_argument("--weight_decay", default=0.01, type=float)
    parser.add_argument("--warmup_steps", default=3000, type=int)
    parser.add_argument("--lr_scheduler_type", default="cosine", type=str)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--fp16_opt_level", default="O1", type=str)
    parser.add_argument("--loha", action="store_true", default=False)
    parser.add_argument("--lora", action="store_true", default=False)
    parser.add_argument("--qlora", action="store_true", default=False)
    parser.add_argument("--tokentune", action="store_true", default=False)
    parser.add_argument("--prefix_length", default=100, type=float)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", nargs="+", default=["gate_proj", "down_proj", "up_proj"])
    parser.add_argument("--model_parallel", action="store_true", default=False)
    parser.add_argument("--dataset_name_or_path", type=str, required=True)
    parser.add_argument("--model_save_path", type=str, required=True)
    parser.add_argument("--save_steps", default=50000, type=int)
    parser.add_argument("--save_total_limit", default=10, type=int)
    parser.add_argument("--model_name_or_path", required=True, type=str)
    parser.add_argument("--add_eos_token", action="store_true", default=False)
    parser.add_argument("--max_length", default=1024, type=int)
    parser.add_argument("--prompt_template_name_or_path", required=True, type=str)
    parser.add_argument("--config", type=str, default="original")
    # [TokenSeek] Instance-aware token selection arguments
    parser.add_argument("--selected_methods", type=str, default="attention")
    parser.add_argument("--attention_map_path", type=str, default=None)

    args = parser.parse_args()
    log_config(args)
    set_seed(42)
    fine_tune(args)


if __name__ == "__main__":
    main()
