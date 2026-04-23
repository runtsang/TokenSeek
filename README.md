# TokenSeek: Memory Efficient Fine Tuning via Instance-Aware Token Ditching

<img src="assets/teaser.jpg">

This repository provides the code for **TokenSeek**, which extends [TokenTune](https://aclanthology.org/2024.emnlp-main.1202/) (EMNLP 2024) with **instance-aware token selection**. Instead of randomly selecting tokens for memory-efficient fine-tuning, TokenSeek uses a combination of backward gradient magnitudes and forward attention scores to identify the most informative tokens per training instance.

## Overview

<img src="assets/tokenseek.jpg">

TokenTune reduces memory usage during fine-tuning by backpropagating through only a subset of input tokens, avoiding the need to cache all intermediate activations. TokenSeek improves upon this by replacing random token selection with an importance-based selection strategy:

1. **Backward Gradient Extraction** -- Run a forward+backward pass (without weight updates) to capture per-token gradient magnitudes from the last transformer layer.
2. **Forward Attention Extraction** -- Extract attention scores from the last layer, averaged across all attention heads.
3. **Score Processing** -- Normalize and split tokens into percentile-based importance groups.
4. **Score Combination** -- Combine gradient and attention scores: `combined = alpha * gradient + (1 - alpha) * attention` (default alpha=0.7).
5. **Training** -- Fine-tune using the selected important tokens instead of random ones.


<img src="assets/poster.jpg">

## How to Install

```bash
conda create -n tokenseek python=3.9 -y
conda activate tokenseek
pip install torch transformers accelerate bitsandbytes peft numpy datasets scipy wandb
```

### Hugging Face Hub Authentication

```bash
export HF_TOKEN="hf_xxxxxxxxxxxxx"
```

## Pipeline

The full MET pipeline consists of five stages. Below are complete commands for each supported model.

### Supported Models

| Model | Config Flag |
|-------|-------------|
| Qwen2.5-0.5B | (use default config) |
| Llama-3.2-1B | `--config ./config/config.json` |
| Llama-3.2-3B | `--config ./config/config_3b.json` |

### Stage 1: Backward Gradient Extraction

Extract per-token gradient magnitudes by running a forward+backward pass without updating model weights.

**Qwen2.5-0.5B:**
```bash
python -u ./tokenseek/backgradient.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --global_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_epochs 1 \
    --max_length 2048 \
    --output_dir ./scores/ \
    --output_filename 05b_grads.pt
```

**Llama-3.2-1B:**
```bash
python -u ./tokenseek/backgradient.py \
    --model_name_or_path meta-llama/Llama-3.2-1B \
    --config ./config/config.json \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --global_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_epochs 1 \
    --max_length 2048 \
    --output_dir ./scores/ \
    --output_filename 1b_grads.pt
```

**Llama-3.2-3B:**
```bash
python -u ./tokenseek/backgradient.py \
    --model_name_or_path meta-llama/Llama-3.2-3B \
    --config ./config/config_3b.json \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --global_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_epochs 1 \
    --max_length 2048 \
    --output_dir ./scores/ \
    --output_filename 3b_grads.pt
```

### Stage 2: Forward Attention Extraction

Extract last-layer attention scores averaged across all heads.

**Qwen2.5-0.5B:**
```bash
python -u ./tokenseek/forward_attention.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --global_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_epochs 1 \
    --max_length 2048 \
    --output_path ./scores/attentions_05b.pt
```

**Llama-3.2-1B:**
```bash
python -u ./tokenseek/forward_attention.py \
    --model_name_or_path meta-llama/Llama-3.2-1B \
    --config ./config/config.json \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --global_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_epochs 1 \
    --max_length 2048 \
    --output_path ./scores/attentions_1b.pt
```

**Llama-3.2-3B:**
```bash
python -u ./tokenseek/forward_attention.py \
    --model_name_or_path meta-llama/Llama-3.2-3B \
    --config ./config/config_3b.json \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --global_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_epochs 1 \
    --max_length 2048 \
    --output_path ./scores/attentions_3b.pt
```

### Stage 3: Process Scores

Normalize raw scores and split tokens into percentile-based importance groups (top 10%, 20%, 30%, 40%, 50%).

**Process gradient scores:**
```bash
python ./tokenseek/attention_score_gradient.py \
    --input_path ./scores/05b_grads.pt \
    --output_path ./scores/05b_grads_processed.pt
```

**Process attention scores:**
```bash
python ./tokenseek/attention_score_pt.py \
    --input_path ./scores/attentions_05b.pt \
    --output_path ./scores/attentions_05b_processed.pt
```

Replace `05b` with `1b` or `3b` for other model sizes.

### Stage 4: Combine Scores

Merge gradient and attention scores into a unified importance score.

```bash
python ./tokenseek/combine_score.py \
    --gradient_path ./scores/05b_grads_processed.pt \
    --attention_path ./scores/attentions_05b_processed.pt \
    --output_path ./scores/combined_05b.pt \
    --alpha 0.7
```

The `--alpha` parameter controls the weighting: `combined = alpha * gradient + (1 - alpha) * attention`.

### Stage 5: Training

Fine-tune the model using instance-aware token selection. The `--prefix_length` parameter specifies the proportion of tokens to select (e.g., `0.3` = top 30%).

#### Qwen2.5-0.5B

**Base (full fine-tuning with TokenTune):**
```bash
python -u ./tokenseek/qw_finetune_selected.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --model_save_path ./models/ \
    --tokentune \
    --bf16 \
    --prefix_length 0.3 \
    --selected_methods attention \
    --attention_map_path ./scores/combined_05b.pt
```

**With LoHa adapter:**
```bash
python -u ./tokenseek/qw_finetune_selected.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --dataset_name_or_path garage-bAInd/Open-Platypus \
    --prompt_template_name_or_path ./tokenseek/alpaca_template.json \
    --model_save_path ./models/ \
    --tokentune \
    --loha \
    --bf16 \
    --prefix_length 0.3 \
    --selected_methods attention \
    --attention_map_path ./scores/combined_05b.pt
```

### Merging Adapter Weights

When using LoRA/QLoRA adapters, merge adapter weights with the base model after training:

```bash
python ./tokenseek/merge.py \
    --base_model_name_or_path meta-llama/Llama-3.2-1B \
    --peft_model_path ./models/<adapter_output_dir>/ \
    --output_dir ./models/<adapter_output_dir>/merged \
    --config ./config/config.json
```

### Evaluation

We use [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (v0.4.2) for evaluation on ARC, HellaSwag, MMLU, TruthfulQA, and WinoGrande.

```bash
conda create -n lm-eval python=3.8 -y
conda activate lm-eval
git clone --branch v0.4.2 https://github.com/EleutherAI/lm-evaluation-harness
cd lm-evaluation-harness
pip install -e .
```

```bash
conda activate lm-eval
accelerate launch -m lm_eval \
    --model hf-auto \
    --model_args pretrained=./models/<model_path>/merged \
    --tasks arc_challenge \
    --batch_size 20 \
    --output_path ./results/<model_path>/arc_challenge.json \
    --device cuda \
    --num_fewshot 25
```

## Directory Structure

```
.
├── config/                          # Model configuration files
│   ├── config.json                  # Llama-3.2-1B config
│   └── config_3b.json               # Llama-3.2-3B config
├── tokenseek/                       # Core source code
│   ├── backgradient.py              # [TokenSeek] Backward gradient extraction
│   ├── forward_attention.py         # [TokenSeek] Forward attention extraction
│   ├── attention_score_gradient.py  # [TokenSeek] Process gradient scores
│   ├── attention_score_pt.py        # [TokenSeek] Process attention scores
│   ├── combine_score.py             # [TokenSeek] Combine gradient + attention scores
│   ├── finetune_selected.py         # [TokenSeek] Training with instance-aware selection (Llama)
│   ├── qw_finetune_selected.py      # [TokenSeek] Training with instance-aware selection (Qwen2)
│   ├── llama_tokentune.py           # TokenTune model implementation for Llama
│   ├── qw_tokentune.py              # [TokenSeek] TokenTune model implementation for Qwen2
│   ├── merge.py                     # Merge LoRA/QLoRA adapter weights
│   ├── prompter.py                  # Prompt template handling
│   ├── alpaca_template.json         # Alpaca-style prompt template
│   └── bert_tokentune.py            # TokenTune model implementation for BERT
├── assets/                          # Figures
├── LICENSE                          # License
└── README.md
```

Files marked with `[TokenSeek]` contain new code or significant modifications by the authors of this work. All additions in shared files are marked with `[TokenSeek]` comments in the source code.

## Citation

If you use this code, please cite both our work and the original TokenTune paper:

```bibtex
@inproceedings{zeng2026tokenseek,
  title={TokenSeek: Memory Efficient Fine Tuning via Instance-Aware Token Ditching},
  author={Zeng, Runjia and Wang, Qifan and Guan, Qiang and Tang, Ruixiang and Huang, Lifu and Wang, Zhenting and Zhang, Xueling and Han, Cheng and Liu, Dongfang},
  booktitle={ICLR},
  year={2026}
}
```

## License

The majority of TokenTune is licensed under CC-BY-NC, however portions of the project are available under separate license terms: Transformers and Platypus are licensed under the Apache 2.0 license.
