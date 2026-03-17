# ============================================================================
# [TokenSeek] Process Backward Gradient Scores
# ============================================================================
# Loads per-sample gradient magnitudes from backgradient.py, normalizes them
# to [0,1], and splits tokens into percentile-based groups for selection.
#
# New code added by the authors of this work (not in original TokenTune).
# ============================================================================
import argparse

import numpy as np
import torch


def process_gradient_scores(input_path: str, output_path: str) -> None:
    """Normalize gradient scores and create percentile-based token splits."""
    data = torch.load(input_path)

    normalized_data = {}
    for key, value in data.items():
        col_sums = value
        if isinstance(col_sums, torch.Tensor):
            col_sums = col_sums.to(torch.float32).cpu().numpy()

        data_min = np.min(col_sums)
        data_max = np.max(col_sums)
        data_range = data_max - data_min

        if data_range < 1e-10:
            normalized = np.zeros_like(col_sums) if data_range == 0 else np.ones_like(col_sums)
        else:
            normalized = (col_sums - data_min) / data_range

        normalized_data[key] = torch.tensor(normalized, dtype=torch.float32)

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
    print(f"Saved gradient-based token splits to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process backward gradient scores for token selection"
    )
    parser.add_argument(
        "--input_path", type=str, required=True,
        help="Path to gradient scores (.pt) from backgradient.py",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Path to save processed gradient splits (.pt)",
    )
    args = parser.parse_args()
    process_gradient_scores(args.input_path, args.output_path)
