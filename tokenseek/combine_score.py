# ============================================================================
# [TokenSeek] Combine Gradient and Attention Scores
# ============================================================================
# Merges backward gradient scores and forward attention scores into a single
# unified importance score: combined = alpha * gradient + (1-alpha) * attention.
# The combined score is then split into percentile-based token groups.
#
# New code added by the authors of this work (not in original TokenTune).
# ============================================================================
import argparse

import numpy as np
import torch


def log_robust_scale(x: np.ndarray) -> np.ndarray:
    """Apply log-based transform that handles positive, negative, and zero values."""
    return np.sign(x) * np.log1p(np.abs(x))


def normalize_min_max(arr: np.ndarray) -> np.ndarray:
    """Normalize array to [0, 1] using min-max scaling."""
    arr = np.asarray(arr)
    min_val = np.min(arr)
    max_val = np.max(arr)
    range_val = max_val - min_val
    if range_val == 0:
        return np.zeros(arr.shape, dtype=np.float64)
    return (arr.astype(np.float64) - min_val) / range_val


def combine_scores(
    gradient_path: str,
    attention_path: str,
    output_path: str,
    alpha: float = 0.7,
) -> None:
    """Combine gradient and attention scores with weighted average."""
    data_grad = torch.load(gradient_path)
    data_attn = torch.load(attention_path)

    keys_grad = set(data_grad.keys())
    keys_attn = set(data_attn.keys())
    if keys_grad != keys_attn:
        print(f"Warning: key mismatch. Grad: {len(keys_grad)}, Attn: {len(keys_attn)}")

    common_keys = keys_grad & keys_attn
    split_data = {}

    for key in common_keys:
        grad_val = data_grad[key]
        attn_val = data_attn[key]

        att_map = attn_val.detach().cpu().to(torch.float32).numpy()
        if len(att_map.shape) == 1:
            size = int(np.sqrt(att_map.shape[0]))
            att_map = att_map.reshape(size, size)
        col_attn = att_map.sum(axis=0)
        col_grad = grad_val.detach().cpu().to(torch.float32).numpy()

        norm_grad = normalize_min_max(col_grad)
        norm_attn = log_robust_scale(col_attn)

        combined = torch.tensor(alpha * norm_grad + (1 - alpha) * norm_attn)

        split_data[key] = {}
        token_lens = {
            str(p): int(p * len(combined))
            for p in [0.1, 0.2, 0.3, 0.4, 0.5]
        }
        _, indices = torch.topk(combined, k=len(combined))
        indices = indices.tolist()
        for percent, length in token_lens.items():
            split_data[key][percent] = indices[:length]
        split_data[key]["len"] = len(combined)

    torch.save(split_data, output_path)
    print(f"Saved combined token importance scores to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combine gradient and attention scores for instance-aware token selection"
    )
    parser.add_argument(
        "--gradient_path", type=str, required=True,
        help="Path to gradient scores (.pt) from backgradient.py",
    )
    parser.add_argument(
        "--attention_path", type=str, required=True,
        help="Path to attention scores (.pt) from forward_attention.py",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Path to save combined importance scores (.pt)",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.7,
        help="Weight for gradient score (1-alpha for attention). Default: 0.7",
    )
    args = parser.parse_args()
    combine_scores(args.gradient_path, args.attention_path, args.output_path, args.alpha)
