# ============================================================================
# [TokenSeek] Process Forward Attention Scores
# ============================================================================
# Loads per-sample attention maps from forward_attention.py, computes
# column-wise sums, normalizes to [0,1], and splits tokens into
# percentile-based groups for selection.
#
# New code added by the authors of this work (not in original TokenTune).
# ============================================================================
import argparse

import numpy as np
import torch


def process_attention_scores(input_path: str, output_path: str) -> None:
    """Normalize attention scores and create percentile-based token splits."""
    data = torch.load(input_path)

    normalized_data = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            att_map = value.detach().cpu().to(torch.float32).numpy()
            if len(att_map.shape) == 1:
                size = int(np.sqrt(att_map.shape[0]))
                att_map = att_map.reshape(size, size)
            col_sums = att_map.sum(axis=0)
            col_min, col_max = np.min(col_sums), np.max(col_sums)
            if col_max - col_min > 0:
                normalized = (col_sums - col_min) / (col_max - col_min)
            else:
                normalized = np.zeros_like(col_sums)
            normalized_data[key] = torch.tensor(normalized)

    # Split tokens by importance percentiles
    split_data = {}
    for key, attn_scores in normalized_data.items():
        split_data[key] = {}
        token_lens = {
            str(p): int(p * len(attn_scores))
            for p in [0.1, 0.2, 0.3, 0.4, 0.5]
        }
        _, indices = torch.topk(attn_scores, k=len(attn_scores))
        indices = indices.tolist()
        for percent, length in token_lens.items():
            split_data[key][percent] = indices[:length]
        split_data[key]["len"] = len(attn_scores)

    torch.save(split_data, output_path)
    print(f"Saved attention-based token splits to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process forward attention scores for token selection"
    )
    parser.add_argument(
        "--input_path", type=str, required=True,
        help="Path to attention scores (.pt) from forward_attention.py",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Path to save processed attention splits (.pt)",
    )
    args = parser.parse_args()
    process_attention_scores(args.input_path, args.output_path)
