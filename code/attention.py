"""
Attention mechanisms for the LLM tutorial.

This module provides:
- SelfAttention: Basic self-attention without trainable weights
- SelfAttentionV1: Self-attention with trainable Q, K, V projections
- CausalAttention: Self-attention with causal masking
- MultiHeadAttention: Multi-head causal self-attention
- MultiHeadAttentionEfficient: Optimized version using combined QKV weights

Reference: Chapter 3 of "Build a Large Language Model (From Scratch)"
"""

import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    """Basic self-attention without trainable weights.

    This is the simplest form of attention, used for educational purposes
    to understand the core mechanism before adding learnable parameters.
    """

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, num_tokens, d_in)

        Returns:
            Context vectors of shape (batch_size, num_tokens, d_in)
        """
        # Compute attention scores via dot product
        attn_scores = x @ x.T  # (num_tokens, num_tokens)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        context_vec = attn_weights @ x
        return context_vec


class SelfAttentionV1(nn.Module):
    """Self-attention with trainable Query, Key, Value projections.

    This is the standard self-attention mechanism used in transformers.
    """

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, num_tokens, d_in)

        Returns:
            Context vectors of shape (batch_size, num_tokens, d_out)
        """
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)  # (b, num_tokens, num_tokens)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec


class CausalAttention(nn.Module):
    """Causal (masked) self-attention.

    Prevents the model from attending to future tokens during training.
    Essential for autoregressive language modeling.
    """

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        # Register causal mask as a buffer (not a parameter)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, num_tokens, d_in)

        Returns:
            Context vectors of shape (batch_size, num_tokens, d_out)
        """
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)

        # Apply causal mask
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # Scaled softmax
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention.

    Splits the embedding dimension across multiple attention heads,
    allowing the model to attend to different representation subspaces.
    """

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, num_tokens, d_in)

        Returns:
            Context vectors of shape (batch_size, num_tokens, d_out)
        """
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)     # (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split into heads: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention with causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # (b, num_heads, num_tokens, num_tokens)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # (b, num_heads, num_tokens, head_dim) -> (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads: (b, num_tokens, num_heads * head_dim) = (b, num_tokens, d_out)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


class MultiHeadAttentionEfficient(nn.Module):
    """Optimized multi-head attention using combined QKV weights.

    Uses a single Linear layer for Q, K, V projections instead of three
    separate layers. This is more efficient and is what PyTorch's
    nn.MultiheadAttention uses internally.
    """

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # Combined QKV projection: d_in -> 3 * d_out
        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        # Single projection for Q, K, V
        qkv = self.qkv(x)  # (b, num_tokens, 3 * d_out)
        queries, keys, values = qkv.chunk(3, dim=-1)

        # Split into heads
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


# ---------------------------------------------------------------------------
# Example usage and demonstration
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(123)

    print("=" * 60)
    print("Self-Attention Mechanisms Demo")
    print("=" * 60)

    # Sample input: 2 batches, 6 tokens, 3 dimensions
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89],   # Your
         [0.55, 0.87, 0.66],   # journey
         [0.57, 0.85, 0.64],   # starts
         [0.22, 0.58, 0.33],   # with
         [0.77, 0.25, 0.10],   # one
         [0.05, 0.80, 0.55]],  # step
        dtype=torch.float32
    )
    batch = torch.stack((inputs, inputs), dim=0)
    print(f"\nInput shape: {batch.shape}")

    # 1. Basic self-attention (no trainable weights)
    print("\n" + "-" * 40)
    print("1. Basic Self-Attention (no weights)")
    print("-" * 40)
    sa = SelfAttention()
    # Note: SelfAttention expects 2D input for simplicity
    context = sa(inputs)
    print(f"Context shape: {context.shape}")
    print(f"Context for 'journey' (2nd token): {context[1]}")

    # 2. Self-attention with trainable weights
    print("\n" + "-" * 40)
    print("2. Self-Attention with Q, K, V projections")
    print("-" * 40)
    d_in, d_out = 3, 2
    sa_v1 = SelfAttentionV1(d_in, d_out)
    context_v1 = sa_v1(batch)
    print(f"Context shape: {context_v1.shape}")

    # 3. Causal attention
    print("\n" + "-" * 40)
    print("3. Causal Attention (with masking)")
    print("-" * 40)
    context_length = batch.shape[1]
    ca = CausalAttention(d_in, d_out, context_length, dropout=0.0)
    context_ca = ca(batch)
    print(f"Context shape: {context_ca.shape}")
    print("Note: Each token only attends to previous tokens")

    # 4. Multi-head attention
    print("\n" + "-" * 40)
    print("4. Multi-Head Attention")
    print("-" * 40)
    d_in, d_out = 3, 6
    num_heads = 2
    mha = MultiHeadAttention(d_in, d_out, context_length, dropout=0.0, num_heads=num_heads)
    context_mha = mha(batch)
    print(f"Context shape: {context_mha.shape}")
    print(f"Number of heads: {num_heads}")
    print(f"Head dimension: {d_out // num_heads}")

    # 5. Efficient multi-head attention
    print("\n" + "-" * 40)
    print("5. Efficient Multi-Head Attention (combined QKV)")
    print("-" * 40)
    mha_eff = MultiHeadAttentionEfficient(d_in, d_out, context_length, dropout=0.0, num_heads=num_heads)
    context_eff = mha_eff(batch)
    print(f"Context shape: {context_eff.shape}")

    # Verify both MHA implementations produce similar shapes
    print("\n" + "=" * 60)
    print("All attention mechanisms demonstrated successfully!")
    print("=" * 60)
