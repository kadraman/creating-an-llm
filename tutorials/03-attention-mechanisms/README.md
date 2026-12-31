# Chapter 3: Coding Attention Mechanisms

## What You'll Learn

- The intuition behind attention mechanisms
- How to implement self-attention from scratch
- Causal (masked) attention for autoregressive modeling
- Multi-head attention for parallel representation learning
- Efficient implementations using combined QKV projections

## What is Attention?

**Attention** is a mechanism that allows a model to focus on different parts of the input when producing each output. In the context of language models, attention determines how much each token should "pay attention to" every other token.

### The Intuition

Consider the sentence: "The cat sat on the mat because **it** was tired."

When processing the word "it", the model should pay more attention to "cat" (or "mat") than to "the" or "because". Attention learns these relationships automatically.

### Attention in Transformers

The transformer uses **self-attention**, where each position in a sequence attends to all positions in the same sequence. This allows the model to capture dependencies regardless of distance.

## Scaled Dot-Product Attention

The core attention mechanism computes:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

Where:
- **Q** (Query): "What am I looking for?"
- **K** (Key): "What do I contain?"
- **V** (Value): "What information do I provide?"
- **d_k**: Dimension of the key vectors (for scaling)

### Step-by-Step Breakdown

1. **Compute attention scores**: `QK^T` — dot product between queries and keys
2. **Scale**: Divide by `sqrt(d_k)` to prevent vanishing gradients
3. **Softmax**: Convert scores to probability distribution
4. **Weighted sum**: Multiply probabilities by values

## Implementation: From Simple to Production

### Step 1: Basic Self-Attention (No Learnable Parameters)

Let's start with the simplest form to understand the mechanics:

```python
import torch

# Sample input: 6 tokens, 3 dimensions each
inputs = torch.tensor([
    [0.43, 0.15, 0.89],  # Your
    [0.55, 0.87, 0.66],  # journey
    [0.57, 0.85, 0.64],  # starts
    [0.22, 0.58, 0.33],  # with
    [0.77, 0.25, 0.10],  # one
    [0.05, 0.80, 0.55]   # step
])

# Step 1: Compute attention scores (dot product)
attn_scores = inputs @ inputs.T
print("Attention scores shape:", attn_scores.shape)  # (6, 6)

# Step 2: Apply softmax to get attention weights
attn_weights = torch.softmax(attn_scores, dim=-1)
print("Attention weights (rows sum to 1):", attn_weights.sum(dim=-1))

# Step 3: Compute context vectors (weighted sum of inputs)
context_vecs = attn_weights @ inputs
print("Context vectors shape:", context_vecs.shape)  # (6, 3)
```

**What's happening?**
- Each token's context vector is a weighted sum of all input tokens
- The weights determine how much each token contributes
- Tokens with higher similarity (dot product) get more weight

### Step 2: Self-Attention with Trainable Weights

Real transformers use **learnable** Query, Key, and Value projections:

```python
import torch.nn as nn

class SelfAttentionV1(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec

# Usage
d_in, d_out = 3, 2
sa = SelfAttentionV1(d_in, d_out)
context = sa(inputs)
print("Output shape:", context.shape)  # (6, 2)
```

**Why project to Q, K, V separately?**
- Allows the model to learn different representations for querying, matching, and aggregating
- The model can learn what to look for (Q), what to offer (K), and what to share (V)

### Step 3: Causal Attention (Masked)

For autoregressive language modeling, we need to prevent tokens from attending to **future** tokens:

```python
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        # Upper triangular mask (1s above diagonal)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)

        # Apply causal mask: set future positions to -inf
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec
```

**How the mask works:**

```
Original attention scores:     After causal mask:
[0.1  0.2  0.3  0.4]          [0.1  -inf  -inf  -inf]
[0.5  0.6  0.7  0.8]          [0.5   0.6  -inf  -inf]
[0.9  1.0  1.1  1.2]    →     [0.9   1.0   1.1  -inf]
[1.3  1.4  1.5  1.6]          [1.3   1.4   1.5   1.6]
```

After softmax, `-inf` becomes 0, so each token only attends to itself and previous tokens.

### Step 4: Multi-Head Attention

Multi-head attention runs multiple attention mechanisms in parallel, allowing the model to capture different types of relationships:

```python
class MultiHeadAttention(nn.Module):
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
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)     # (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split into heads: (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose for batched matrix multiply: (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute attention scores: (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)

        # Apply causal mask
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # Scaled softmax
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum: (b, num_heads, num_tokens, head_dim)
        context_vec = attn_weights @ values

        # Transpose back: (b, num_tokens, num_heads, head_dim)
        context_vec = context_vec.transpose(1, 2)

        # Combine heads: (b, num_tokens, d_out)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)

        # Optional output projection
        context_vec = self.out_proj(context_vec)

        return context_vec
```

**Visualizing multi-head attention:**

```
Input: (batch=2, tokens=6, d_in=768)
           │
           ├── Linear → Q, K, V: (2, 6, 768)
           │
           ├── Split into 12 heads: (2, 6, 12, 64)
           │
           ├── Transpose: (2, 12, 6, 64)
           │
           ├── Attention per head: (2, 12, 6, 6) @ (2, 12, 6, 64) → (2, 12, 6, 64)
           │
           ├── Transpose back: (2, 6, 12, 64)
           │
           ├── Concatenate heads: (2, 6, 768)
           │
           └── Output projection: (2, 6, 768)
```

### Step 5: Efficient Multi-Head Attention

We can combine Q, K, V projections into a single matrix multiplication for efficiency:

```python
class MultiHeadAttentionEfficient(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # Single combined projection: d_in → 3 * d_out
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

        # Split into heads and transpose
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
```

## Visualizing Attention Weights

```python
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_attention(attn_weights, tokens):
    """Visualize attention weights as a heatmap."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(attn_weights.detach().numpy(),
                xticklabels=tokens,
                yticklabels=tokens,
                cmap="viridis",
                annot=True,
                fmt=".2f")
    plt.xlabel("Key tokens")
    plt.ylabel("Query tokens")
    plt.title("Attention Weights")
    plt.show()

# Example usage
tokens = ["Your", "journey", "starts", "with", "one", "step"]
# attn_weights would be extracted from the model
```

## Exercises

### Exercise 3.1: Implement Cross-Attention

Modify the self-attention mechanism to support **cross-attention**, where queries come from one sequence and keys/values come from another. This is used in encoder-decoder transformers.

**Hint**: The forward pass should accept two inputs: `x_queries` and `x_kv`.

### Exercise 3.2: Attention Score Analysis

Compute and visualize the attention scores for a sample input. Answer:
- Which token pairs have the highest attention scores?
- How does the causal mask change the attention pattern?
- What happens to attention weights as sequence length increases?

### Exercise 3.3: Different Number of Heads

Experiment with different numbers of attention heads (1, 2, 4, 8, 16). For each configuration:
- Record the output shape
- Count the number of parameters
- Measure inference time

How does the number of heads affect model capacity and speed?

### Exercise 3.4: Implement Relative Position Bias

Instead of absolute position embeddings, implement a simple **relative position bias** that adds a learnable bias to attention scores based on the relative distance between tokens.

**Hint**: Create a bias matrix of shape `(context_length, context_length)` where `bias[i, j]` represents the bias for position `i` attending to position `j`.

### Exercise 3.5: Attention Dropout Analysis

Add dropout to attention weights and analyze its effect:
- Train a small model with and without attention dropout
- Compare training stability and final loss
- Visualize how dropout affects attention patterns

## Summary

- **Self-attention** allows tokens to interact with each other
- **Query, Key, Value** projections let the model learn what to attend to
- **Causal masking** prevents attending to future tokens
- **Multi-head attention** captures diverse relationships in parallel
- **Scaling** by `sqrt(d_k)` prevents vanishing gradients
- **Efficient implementations** combine QKV projections for speed

## Next Steps

Continue to [Chapter 4: GPT Model Architecture](../04-gpt-architecture/README.md) to assemble all components into a complete model!

---

**Reference**: Chapter 3 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka
