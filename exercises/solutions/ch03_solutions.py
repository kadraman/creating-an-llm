"""
Chapter 3 Solutions: Attention Mechanisms
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x_queries, x_kv):
        queries = self.W_query(x_queries)
        keys = self.W_key(x_kv)
        values = self.W_value(x_kv)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec


def solution_3_1():
    print("Exercise 3.1 Solution: Cross-Attention")
    print("-" * 40)

    d_in, d_out = 8, 8
    cross_attn = CrossAttention(d_in, d_out)

    x_dec = torch.randn(2, 5, d_in)
    x_enc = torch.randn(2, 10, d_in)

    output = cross_attn(x_dec, x_enc)
    print(f"Decoder input shape: {x_dec.shape}")
    print(f"Encoder output shape: {x_enc.shape}")
    print(f"Cross-attention output shape: {output.shape}")
    print(f"Expected: (2, 5, {d_out}) - queries determine output length")
    assert output.shape == (2, 5, d_out)
    print("✓ Passed!")


def solution_3_2():
    print("\nExercise 3.2 Solution: Attention Score Analysis")
    print("-" * 40)

    inputs = torch.tensor([
        [0.43, 0.15, 0.89],
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55],
    ])

    tokens = ["Your", "journey", "starts", "with", "one", "step"]

    attn_scores = inputs @ inputs.T
    print(f"Attention scores shape: {attn_scores.shape}")
    print(f"\nAttention scores matrix:")
    print("       " + " ".join(f"{t:>8s}" for t in tokens))
    for i, token in enumerate(tokens):
        row = " ".join(f"{attn_scores[i, j]:8.3f}" for j in range(len(tokens)))
        print(f"{token:>6s} {row}")

    # Find highest scoring pair (excluding self-attention)
    mask = ~torch.eye(len(tokens), dtype=bool)
    masked_scores = attn_scores.masked_fill(~mask, float("-inf"))
    max_idx = torch.argmax(masked_scores)
    i, j = div(max_idx.item(), len(tokens))
    print(f"\nHighest attention: '{tokens[i]}' -> '{tokens[j]}' (score: {attn_scores[i, j]:.3f})")

    # Apply causal mask
    causal_mask = torch.triu(torch.ones(len(tokens), len(tokens)), diagonal=1).bool()
    masked_scores_causal = attn_scores.masked_fill(causal_mask, float("-inf"))
    causal_weights = torch.softmax(masked_scores_causal, dim=-1)

    print(f"\nCausal attention weights (lower triangular):")
    print("       " + " ".join(f"{t:>8s}" for t in tokens))
    for i, token in enumerate(tokens):
        row = " ".join(f"{causal_weights[i, j]:8.3f}" for j in range(len(tokens)))
        print(f"{token:>6s} {row}")

    print("\n✓ Complete!")


def solution_3_3():
    print("\nExercise 3.3 Solution: Different Number of Heads")
    print("-" * 40)

    from code.attention import MultiHeadAttention
    import time

    d_in, d_out = 64, 64
    context_length = 16
    batch_size, seq_len = 2, 16

    x = torch.randn(batch_size, seq_len, d_in)

    print(f"d_in={d_in}, d_out={d_out}, seq_len={seq_len}")
    print(f"\n{'Heads':>6s} {'Head Dim':>9s} {'Params':>10s} {'Time (ms)':>10s}")
    print("-" * 40)

    for num_heads in [1, 2, 4, 8, 16, 32]:
        if d_out % num_heads != 0:
            continue

        mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads)
        num_params = sum(p.numel() for p in mha.parameters())

        # Warmup
        _ = mha(x)

        # Time it
        start = time.time()
        for _ in range(100):
            _ = mha(x)
        elapsed = (time.time() - start) / 100 * 1000

        print(f"{num_heads:6d} {d_out // num_heads:9d} {num_params:10,d} {elapsed:10.3f}")

    print("\nKey insight: Parameter count is the same regardless of num_heads!")
    print("The Q, K, V projections are d_in × d_out regardless of head count.")
    print("More heads = different view of same total capacity.")
    print("✓ Complete!")


class RelativePositionBias(nn.Module):
    def __init__(self, num_heads, context_length):
        super().__init__()
        self.num_heads = num_heads
        self.context_length = context_length
        # Bias table for relative positions: -(L-1) to +(L-1)
        self.relative_bias = nn.Parameter(
            torch.zeros(num_heads, 2 * context_length - 1)
        )
        nn.init.normal_(self.relative_bias, std=0.02)

    def forward(self, seq_len):
        # Compute relative positions
        positions = torch.arange(seq_len)
        relative_positions = positions[:, None] - positions[None, :]
        # Shift to valid index range [0, 2*L-2]
        relative_positions = relative_positions + self.context_length - 1
        # Gather bias values: (num_heads, seq_len, seq_len)
        bias = self.relative_bias[:, relative_positions]
        return bias


def solution_3_4():
    print("\nExercise 3.4 Solution: Relative Position Bias")
    print("-" * 40)

    num_heads = 4
    context_length = 16
    rpb = RelativePositionBias(num_heads, context_length)

    seq_len = 8
    bias = rpb(seq_len)

    print(f"Number of heads: {num_heads}")
    print(f"Sequence length: {seq_len}")
    print(f"Bias shape: {bias.shape}")
    print(f"Expected: ({num_heads}, {seq_len}, {seq_len})")

    print(f"\nBias values for head 0:")
    print(bias[0].detach().numpy().round(3))

    print("\n✓ Complete!")


def solution_3_5():
    print("\nExercise 3.5 Solution: Attention Dropout Analysis")
    print("-" * 40)

    from code.attention import MultiHeadAttention

    d_in, d_out = 32, 32
    context_length = 8
    num_heads = 4
    x = torch.randn(1, context_length, d_in)

    print(f"Running 100 forward passes per dropout rate...")
    print(f"\n{'Dropout':>8s} {'Output Std':>12s} {'Mean Pairwise Diff':>18s}")
    print("-" * 40)

    for dropout_rate in [0.0, 0.1, 0.3, 0.5]:
        mha = MultiHeadAttention(
            d_in, d_out, context_length, dropout_rate, num_heads
        )
        mha.train()

        outputs = []
        for _ in range(100):
            with torch.no_grad():
                out = mha(x)
            outputs.append(out)

        outputs = torch.stack(outputs)
        output_std = outputs.std(dim=0).mean().item()

        # Mean pairwise difference
        diffs = []
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                diffs.append((outputs[i] - outputs[j]).abs().mean().item())
        mean_diff = sum(diffs) / len(diffs) if diffs else 0

        print(f"{dropout_rate:8.1f} {output_std:12.6f} {mean_diff:18.6f}")

    print("\nKey insight: Higher dropout → higher variance in outputs")
    print("This is why we use model.eval() during inference!")
    print("✓ Complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 3 Solutions: Attention Mechanisms")
    print("=" * 60)

    solution_3_1()
    solution_3_2()
    solution_3_3()
    solution_3_4()
    solution_3_5()

    print("\n" + "=" * 60)
    print("All Chapter 3 solutions displayed!")
    print("=" * 60)
