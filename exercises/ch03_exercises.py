"""
Chapter 3 Exercises: Attention Mechanisms

Complete each exercise below. Solutions are in solutions/ch03_solutions.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Exercise 3.1: Implement Cross-Attention
# ---------------------------------------------------------------------------
# Modify self-attention to support cross-attention where queries come from
# one sequence and keys/values come from another.

class CrossAttention(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        # TODO: Define Q, K, V projection layers
        self.W_query = None
        self.W_key = None
        self.W_value = None

    def forward(self, x_queries, x_kv):
        # TODO: Implement cross-attention
        # queries from x_queries, keys and values from x_kv
        # 1. Project inputs
        # 2. Compute attention scores: Q @ K^T
        # 3. Scale and apply softmax
        # 4. Compute weighted sum: attn_weights @ V
        pass


def exercise_3_1():
    print("Exercise 3.1: Cross-Attention")
    print("-" * 40)

    d_in, d_out = 8, 8
    cross_attn = CrossAttention(d_in, d_out)

    # Decoder input (queries)
    x_dec = torch.randn(2, 5, d_in)  # (batch, seq_len, d_in)
    # Encoder output (keys, values)
    x_enc = torch.randn(2, 10, d_in)  # (batch, seq_len, d_in)

    # TODO: Run cross-attention
    # output = cross_attn(x_dec, x_enc)
    # print(f"Output shape: {output.shape}")  # Should be (2, 5, d_out)

    print("✓ Exercise 3.1 complete!")


# ---------------------------------------------------------------------------
# Exercise 3.2: Attention Score Analysis
# ---------------------------------------------------------------------------
# Compute and analyze attention scores for a sample input.

def exercise_3_2():
    print("\nExercise 3.2: Attention Score Analysis")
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

    # TODO: Compute attention scores (dot product)
    attn_scores = None
    # attn_scores = inputs @ inputs.T

    # TODO: Find the token pair with highest attention score
    # Hint: Use torch.max() or torch.argmax()

    # TODO: Apply causal mask and recompute
    # How does masking change the attention pattern?

    print(f"Attention scores shape: {attn_scores.shape if attn_scores is not None else 'TODO'}")
    print("✓ Exercise 3.2 complete!")


# ---------------------------------------------------------------------------
# Exercise 3.3: Different Number of Heads
# ---------------------------------------------------------------------------
# Experiment with different numbers of attention heads.

def exercise_3_3():
    print("\nExercise 3.3: Different Number of Heads")
    print("-" * 40)

    from code.attention import MultiHeadAttention

    d_in, d_out = 64, 64
    context_length = 16
    batch_size, seq_len = 2, 16

    x = torch.randn(batch_size, seq_len, d_in)

    for num_heads in [1, 2, 4, 8, 16]:
        if d_out % num_heads != 0:
            print(f"  Skipping num_heads={num_heads} (not divisible)")
            continue

        # TODO: Create MHA with num_heads
        mha = None
        # mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads)

        # TODO: Count parameters
        num_params = 0
        # num_params = sum(p.numel() for p in mha.parameters())

        # TODO: Measure output shape
        # output = mha(x)

        print(f"  num_heads={num_heads:2d}: params={num_params}, "
              f"head_dim={d_out // num_heads}")

    print("✓ Exercise 3.3 complete!")


# ---------------------------------------------------------------------------
# Exercise 3.4: Relative Position Bias
# ---------------------------------------------------------------------------
# Implement a simple relative position bias for attention scores.

class RelativePositionBias(nn.Module):
    def __init__(self, num_heads, context_length):
        super().__init__()
        self.num_heads = num_heads
        self.context_length = context_length
        # TODO: Create a learnable bias table
        # Shape: (num_heads, 2 * context_length - 1)
        # This represents bias for each relative position distance
        self.relative_bias = None

    def forward(self, seq_len):
        # TODO: Compute relative position indices
        # Hint: positions[i] - positions[j] + context_length - 1
        # Return bias tensor of shape (num_heads, seq_len, seq_len)
        pass


def exercise_3_4():
    print("\nExercise 3.4: Relative Position Bias")
    print("-" * 40)

    num_heads = 4
    context_length = 16
    rpb = RelativePositionBias(num_heads, context_length)

    # TODO: Get bias for a sequence
    # bias = rpb(8)  # For seq_len=8
    # print(f"Bias shape: {bias.shape}")  # Should be (4, 8, 8)

    print("✓ Exercise 3.4 complete!")


# ---------------------------------------------------------------------------
# Exercise 3.5: Attention Dropout Analysis
# ---------------------------------------------------------------------------
# Analyze the effect of dropout on attention weights.

def exercise_3_5():
    print("\nExercise 3.5: Attention Dropout Analysis")
    print("-" * 40)

    from code.attention import MultiHeadAttention

    d_in, d_out = 32, 32
    context_length = 8
    num_heads = 4
    x = torch.randn(1, context_length, d_in)

    for dropout_rate in [0.0, 0.1, 0.3, 0.5]:
        mha = MultiHeadAttention(
            d_in, d_out, context_length, dropout_rate, num_heads
        )
        mha.train()  # Enable dropout

        # TODO: Run forward pass multiple times and measure variance
        outputs = []
        for _ in range(10):
            # out = mha(x)
            # outputs.append(out)
            pass

        # TODO: Compute variance across runs
        # Higher dropout should increase variance

        print(f"  dropout={dropout_rate:.1f}: (variance analysis TODO)")

    print("✓ Exercise 3.5 complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 3 Exercises: Attention Mechanisms")
    print("=" * 60)

    exercise_3_1()
    exercise_3_2()
    exercise_3_3()
    exercise_3_4()
    exercise_3_5()

    print("\n" + "=" * 60)
    print("All Chapter 3 exercises completed!")
    print("Check solutions/ch03_solutions.py for reference implementations.")
    print("=" * 60)
