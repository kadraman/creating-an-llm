"""
Chapter 3 Example: Attention Mechanisms

Run this script to see different attention mechanisms in action.
Usage: python attention_example.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
from code.attention import (
    SelfAttention, SelfAttentionV1, CausalAttention,
    MultiHeadAttention, MultiHeadAttentionEfficient
)


def main():
    torch.manual_seed(123)

    print("=" * 60)
    print("Chapter 3: Attention Mechanisms Examples")
    print("=" * 60)

    # Sample input: "Your journey starts with one step"
    inputs = torch.tensor([
        [0.43, 0.15, 0.89],  # Your
        [0.55, 0.87, 0.66],  # journey
        [0.57, 0.85, 0.64],  # starts
        [0.22, 0.58, 0.33],  # with
        [0.77, 0.25, 0.10],  # one
        [0.05, 0.80, 0.55],  # step
    ], dtype=torch.float32)

    batch = torch.stack((inputs, inputs), dim=0)  # (2, 6, 3)
    print(f"\nInput shape: {batch.shape} (batch=2, tokens=6, dims=3)")

    # --- Part 1: Basic Self-Attention ---
    print("\n" + "-" * 40)
    print("Part 1: Basic Self-Attention (no learnable weights)")
    print("-" * 40)

    # Compute attention scores manually
    attn_scores = inputs @ inputs.T
    attn_weights = torch.softmax(attn_scores, dim=-1)
    context = attn_weights @ inputs

    print(f"Attention scores shape: {attn_scores.shape}")
    print(f"Attention weights shape: {attn_weights.shape}")
    print(f"Context vectors shape: {context.shape}")
    print(f"\nAttention weights for 'journey' (token 1):")
    print(f"  {attn_weights[1].detach().numpy().round(3)}")

    # --- Part 2: Self-Attention with Q, K, V ---
    print("\n" + "-" * 40)
    print("Part 2: Self-Attention with Learnable Q, K, V Projections")
    print("-" * 40)

    d_in, d_out = 3, 2
    sa_v1 = SelfAttentionV1(d_in, d_out)
    context_v1 = sa_v1(batch)

    print(f"d_in={d_in}, d_out={d_out}")
    print(f"Output shape: {context_v1.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in sa_v1.parameters())}")

    # --- Part 3: Causal Attention ---
    print("\n" + "-" * 40)
    print("Part 3: Causal Attention (with Future Masking)")
    print("-" * 40)

    context_length = batch.shape[1]
    ca = CausalAttention(d_in, d_out, context_length, dropout=0.0)

    # Show the mask
    print(f"Causal mask ({context_length}x{context_length}):")
    print(ca.mask.int())

    context_ca = ca(batch)
    print(f"\nOutput shape: {context_ca.shape}")
    print("Notice: each token only attends to itself and previous tokens")

    # --- Part 4: Multi-Head Attention ---
    print("\n" + "-" * 40)
    print("Part 4: Multi-Head Attention")
    print("-" * 40)

    d_in, d_out = 3, 6
    num_heads = 2
    mha = MultiHeadAttention(
        d_in, d_out, context_length, dropout=0.0, num_heads=num_heads
    )
    context_mha = mha(batch)

    print(f"d_in={d_in}, d_out={d_out}, num_heads={num_heads}")
    print(f"head_dim = d_out / num_heads = {d_out // num_heads}")
    print(f"Output shape: {context_mha.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in mha.parameters())}")

    # --- Part 5: Efficient Multi-Head Attention ---
    print("\n" + "-" * 40)
    print("Part 5: Efficient Multi-Head Attention (Combined QKV)")
    print("-" * 40)

    mha_eff = MultiHeadAttentionEfficient(
        d_in, d_out, context_length, dropout=0.0, num_heads=num_heads
    )
    context_eff = mha_eff(batch)

    print(f"Output shape: {context_eff.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in mha_eff.parameters())}")

    # Compare parameter counts
    mha_params = sum(p.numel() for p in mha.parameters())
    eff_params = sum(p.numel() for p in mha_eff.parameters())
    print(f"\nParameter comparison:")
    print(f"  Standard MHA:  {mha_params} params")
    print(f"  Efficient MHA: {eff_params} params")

    # --- Part 6: Scaling to Realistic Dimensions ---
    print("\n" + "-" * 40)
    print("Part 6: Realistic GPT-2 Scale")
    print("-" * 40)

    # GPT-2 Small dimensions
    batch_size = 2
    seq_len = 16
    emb_dim = 768
    num_heads = 12

    realistic_input = torch.randn(batch_size, seq_len, emb_dim)
    mha_large = MultiHeadAttention(
        emb_dim, emb_dim, seq_len, dropout=0.1, num_heads=num_heads
    )
    output_large = mha_large(realistic_input)

    print(f"Input shape:  {realistic_input.shape}")
    print(f"Output shape: {output_large.shape}")
    print(f"Parameters:   {sum(p.numel() for p in mha_large.parameters()):,}")

    print("\n" + "=" * 60)
    print("Chapter 3 examples complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
