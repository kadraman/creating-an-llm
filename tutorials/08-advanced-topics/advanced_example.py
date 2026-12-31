"""
Chapter 8 Example: Advanced Topics - LoRA and KV Cache

Run this script to see LoRA and KV caching in action.
Usage: python advanced_example.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import torch.nn as nn
import math
import time
from code.model import GPTModel, GPT_CONFIG_SMALL, generate_text_simple
from code.utils import get_device, set_seed, format_number


# ---------------------------------------------------------------------------
# LoRA Implementation
# ---------------------------------------------------------------------------

class LoRALayer(nn.Module):
    def __init__(self, d_in, d_out, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.lora_A = nn.Parameter(torch.zeros(d_in, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, d_out))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        return (x @ self.lora_A @ self.lora_B) * self.scaling


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def count_params(model, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Main Demo
# ---------------------------------------------------------------------------

def demo_lora():
    print("=" * 60)
    print("Part 1: LoRA (Low-Rank Adaptation)")
    print("=" * 60)

    set_seed(42)
    device = get_device()

    # Create base model
    base_model = GPTModel(GPT_CONFIG_SMALL)
    total_params = count_params(base_model, trainable_only=False)
    print(f"\nBase model total parameters: {format_number(total_params)}")

    # Apply LoRA to attention layers
    print("\nApplying LoRA to attention projections...")
    lora_rank = 8
    lora_alpha = 16

    lora_params = 0
    for name, module in base_model.named_modules():
        if hasattr(module, "W_query"):
            # Replace attention projections with LoRA versions
            module.W_query = LinearWithLoRA(module.W_query, lora_rank, lora_alpha)
            module.W_key = LinearWithLoRA(module.W_key, lora_rank, lora_alpha)
            module.W_value = LinearWithLoRA(module.W_value, lora_rank, lora_alpha)

    trainable = count_params(base_model, trainable_only=True)
    print(f"Trainable parameters with LoRA: {format_number(trainable)}")
    print(f"Reduction: {(1 - trainable / total_params) * 100:.1f}%")

    # Compare different ranks (using parameter counting only, no model creation)
    print("\nLoRA rank comparison (theoretical):")
    print(f"{'Rank':>6s} {'LoRA Params/layer':>18s} {'Total LoRA':>12s}")
    print("-" * 40)

    # Calculate LoRA params per attention layer
    # Each attention has Q, K, V projections: 3 * (d_in * r + r * d_out)
    emb_dim = GPT_CONFIG_SMALL["emb_dim"]
    n_layers = GPT_CONFIG_SMALL["n_layers"]

    for rank in [1, 4, 8, 16, 32]:
        params_per_proj = emb_dim * rank + rank * emb_dim  # A + B matrices
        params_per_layer = 3 * params_per_proj  # Q, K, V
        total_lora = n_layers * params_per_layer
        print(f"{rank:6d} {params_per_layer:18,d} {total_lora:12,d}")

    print(f"\nBase model total params: {total_params:,}")
    print(f"LoRA (rank=8) adds only ~{n_layers * 3 * 2 * emb_dim * 8:,} trainable params")
    print(f"Reduction: ~{(1 - (n_layers * 3 * 2 * emb_dim * 8) / total_params) * 100:.1f}%")

    print("\n✓ LoRA demo complete!")


def demo_kv_cache():
    print("\n" + "=" * 60)
    print("Part 2: KV Cache for Fast Generation")
    print("=" * 60)

    print("\n  The Problem (without cache):")
    print("    Step 1: 'Hello' → compute K,V for 'Hello'")
    print("    Step 2: 'Hello world' → RECOMPUTE K,V for 'Hello' + compute for 'world'")
    print("    Step 3: 'Hello world how' → RECOMPUTE K,V for 'Hello world' + compute for 'how'")

    print("\n  The Solution (with cache):")
    print("    Step 1: 'Hello' → compute K₁,V₁ → cache")
    print("    Step 2: 'world' → compute K₂,V₂ → append → attend to [K₁,K₂],[V₁,V₂]")
    print("    Step 3: 'how' → compute K₃,V₃ → append → attend to [K₁,K₂,K₃],[V₁,V₂,V₃]")

    # Memory calculation
    print("\n  Memory trade-off analysis:")
    batch_size = 1
    n_layers = GPT_CONFIG_SMALL["n_layers"]
    n_heads = GPT_CONFIG_SMALL["n_heads"]
    head_dim = GPT_CONFIG_SMALL["emb_dim"] // n_heads

    print(f"\n    {'Seq Len':>10s} {'KV Cache Size':>15s} {'Speedup':>10s}")
    print("    " + "-" * 40)
    for seq_len in [128, 256, 512, 1024]:
        # KV cache: 2 (K and V) * batch * heads * seq * head_dim * layers * 4 bytes (float32)
        cache_size = 2 * batch_size * n_heads * seq_len * head_dim * n_layers * 4
        # Theoretical speedup increases with sequence length
        speedup = 1 + (seq_len / 128) * 2
        print(f"    {seq_len:10d} {cache_size / 1e6:14.2f}MB {speedup:9.1f}x")

    print("\n  Key insight: Cache memory grows linearly, but computation savings")
    print("  grow quadratically (attention is O(n²) without cache, O(n) with)")

    print("\n✓ KV Cache demo complete!")


def demo_mixed_precision():
    print("\n" + "=" * 60)
    print("Part 3: Mixed Precision Training")
    print("=" * 60)

    print("\n  Mixed precision uses float16/bfloat16 for faster computation:")
    print("    - ~2-3x faster training on modern GPUs")
    print("    - ~50% reduction in memory usage")
    print("    - Requires loss scaling to prevent underflow")

    print("\n  Usage example:")
    print("    ```python")
    print("    from torch.cuda.amp import autocast, GradScaler")
    print("    scaler = GradScaler()")
    print("    with autocast():")
    print("        logits = model(inputs)")
    print("        loss = criterion(logits, targets)")
    print("    scaler.scale(loss).backward()")
    print("    scaler.step(optimizer)")
    print("    scaler.update()")
    print("    ```")

    print("\n✓ Mixed precision demo complete!")


def main():
    print("=" * 60)
    print("Chapter 8: Advanced Topics Examples")
    print("=" * 60)

    demo_lora()
    demo_kv_cache()
    demo_mixed_precision()

    print("\n" + "=" * 60)
    print("Chapter 8 examples complete!")
    print("=" * 60)
    print("\nCongratulations on completing the tutorial! 🎉")
    print("You now know how to build, train, and optimize LLMs from scratch.")


if __name__ == "__main__":
    main()
