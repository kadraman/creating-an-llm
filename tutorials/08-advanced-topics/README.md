# Chapter 8: Advanced Topics and Optimizations

## What You'll Learn

- **LoRA** (Low-Rank Adaptation) for parameter-efficient finetuning
- **KV Caching** for faster text generation
- **Mixed precision training** for speed
- **Gradient checkpointing** for memory efficiency
- **Model quantization** for deployment
- Performance profiling and optimization

## 1. LoRA: Low-Rank Adaptation

**LoRA** finetunes large models by training small low-rank matrices instead of all parameters.

### The Idea

Instead of updating the full weight matrix `W` (d×d), LoRA learns two small matrices `A` (d×r) and `B` (r×d) where `r << d`:

```
Standard finetuning:  W_new = W + ΔW        (d×d parameters to train)
LoRA:                 W_new = W + B·A       (2·d·r parameters to train)
```

For `d=768` and `r=8`: Full finetuning trains 589,824 params, LoRA trains only 12,288 params (**98% reduction**).

### Implementation

```python
import torch
import torch.nn as nn
import math

class LoRALayer(nn.Module):
    def __init__(self, d_in, d_out, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Low-rank matrices
        self.lora_A = nn.Parameter(torch.zeros(d_in, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, d_out))

        # Initialize A with Kaiming uniform, B with zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # x: (..., d_in)
        # LoRA contribution: x @ A @ B * scaling
        return (x @ self.lora_A @ self.lora_B) * self.scaling

class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

        # Freeze original weights
        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.linear(x) + self.lora(x)

def apply_lora_to_model(model, rank=8, alpha=16, target_modules=None):
    """Apply LoRA to specific modules in a model.

    Args:
        model: PyTorch model
        rank: LoRA rank (lower = fewer parameters)
        alpha: LoRA scaling factor
        target_modules: List of module name patterns to apply LoRA to
                       (e.g., ["W_query", "W_key", "W_value"])
    """
    if target_modules is None:
        target_modules = ["W_query", "W_key", "W_value", "out_proj"]

    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                # Replace with LoRA version
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                parent = model.get_submodule(parent_name) if parent_name else model
                setattr(parent, child_name, LinearWithLoRA(module, rank, alpha))

    return model

# Usage example
def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# base_model = GPTModel(GPT_CONFIG_124M)
# print(f"Original params: {count_trainable_params(base_model):,}")

# lora_model = apply_lora_to_model(base_model, rank=8, alpha=16)
# print(f"LoRA trainable params: {count_trainable_params(lora_model):,}")
```

### LoRA Hyperparameters

| Parameter | Typical Value | Effect |
|-----------|--------------|--------|
| `rank` (r) | 4, 8, 16, 32 | Higher = more capacity, more params |
| `alpha` | 16, 32 | Scaling factor (alpha/r is the effective scale) |
| Target modules | Q, V only or Q, K, V, O | More modules = more adaptation |

## 2. KV Caching for Fast Generation

During autoregressive generation, we recompute attention for all previous tokens at each step. **KV caching** stores the Key and Value projections to avoid redundant computation.

### The Problem

```
Step 1: "Hello" → compute K, V for "Hello"
Step 2: "Hello world" → recompute K, V for "Hello" + compute for "world"  ← Wasteful!
Step 3: "Hello world how" → recompute K, V for "Hello world" + compute for "how"  ← Very wasteful!
```

### The Solution

```
Step 1: "Hello" → compute K₁, V₁ → cache
Step 2: "world" → compute K₂, V₂ → append to cache → attend to [K₁,K₂], [V₁,V₂]
Step 3: "how" → compute K₃, V₃ → append to cache → attend to [K₁,K₂,K₃], [V₁,V₂,V₃]
```

### Implementation

```python
class CachedMultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # Cache for K and V
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)

    def forward(self, x, use_cache=False):
        b, num_tokens, d_in = x.shape

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # Split into heads
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        if use_cache:
            # Concatenate with cached K, V
            if self.cache_k is not None:
                keys = torch.cat([self.cache_k, keys], dim=2)
                values = torch.cat([self.cache_v, values], dim=2)
            self.cache_k = keys
            self.cache_v = values

        # Compute attention
        attn_scores = queries @ keys.transpose(2, 3)

        # Causal mask (only needed if not using cache, or for the new tokens)
        if not use_cache or self.cache_k is None:
            mask = torch.triu(
                torch.ones(num_tokens, num_tokens, device=x.device), diagonal=1
            ).bool()
            attn_scores.masked_fill_(mask, -torch.inf)
        else:
            # When using cache, only mask the current tokens' future positions
            cache_len = self.cache_k.shape[2] - num_tokens
            mask = torch.triu(
                torch.ones(num_tokens, keys.shape[2], device=x.device), 
                diagonal=1 + cache_len
            ).bool()
            attn_scores.masked_fill_(mask, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec

    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None


def generate_with_kv_cache(model, idx, max_new_tokens, context_size):
    """Generate text using KV cache for efficiency."""
    # Reset all caches
    for module in model.modules():
        if hasattr(module, "reset_cache"):
            module.reset_cache()

    # Process the prompt (fill cache)
    with torch.no_grad():
        logits = model(idx)  # This fills the cache

    generated = idx

    for _ in range(max_new_tokens):
        # Only process the last token
        last_token = generated[:, -1:]

        with torch.no_grad():
            logits = model(last_token)  # Uses cached K, V

        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        generated = torch.cat((generated, idx_next), dim=1)

        if generated.shape[1] >= context_size:
            break

    return generated
```

### Performance Comparison

```python
import time

def benchmark_generation(model, idx, max_new_tokens=100):
    # Without cache
    start = time.time()
    _ = generate_text_simple(model, idx, max_new_tokens, 1024)
    time_no_cache = time.time() - start

    # With cache
    start = time.time()
    _ = generate_with_kv_cache(model, idx, max_new_tokens, 1024)
    time_with_cache = time.time() - start

    print(f"Without cache: {time_no_cache:.2f}s")
    print(f"With cache: {time_with_cache:.2f}s")
    print(f"Speedup: {time_no_cache / time_with_cache:.1f}x")
```

## 3. Mixed Precision Training

Use `float16` or `bfloat16` to speed up training and reduce memory:

```python
from torch.cuda.amp import autocast, GradScaler

def train_with_mixed_precision(model, train_loader, optimizer, device, num_epochs):
    scaler = GradScaler()

    for epoch in range(num_epochs):
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()

            # Autocast to float16
            with autocast():
                logits = model(input_batch.to(device))
                loss = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1),
                    target_batch.to(device).flatten()
                )

            # Scaled backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
```

**Benefits:**
- ~2-3x faster training on modern GPUs
- ~50% reduction in memory usage
- Minimal impact on model quality (with proper loss scaling)

## 4. Gradient Checkpointing

Trade compute for memory by recomputing activations during backward pass:

```python
from torch.utils.checkpoint import checkpoint

class TransformerBlockWithCheckpointing(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # ... same as TransformerBlock ...
        self.use_checkpointing = False

    def forward(self, x):
        if self.use_checkpointing and self.training:
            x = checkpoint(self._forward_impl, x)
        else:
            x = self._forward_impl(x)
        return x

    def _forward_impl(self, x):
        # Standard transformer block forward pass
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x

# Enable checkpointing
for block in model.trf_blocks:
    block.use_checkpointing = True
```

**Trade-off:** ~30% slower training, but enables training much larger models.

## 5. Model Quantization

Reduce model size by using lower precision weights:

```python
# Post-training quantization (dynamic)
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},  # Quantize all Linear layers
    dtype=torch.qint8
)

# Compare sizes
def get_model_size(model):
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1e6  # MB

print(f"Original size: {get_model_size(model):.1f} MB")
print(f"Quantized size: {get_model_size(quantized_model):.1f} MB")
```

## Exercises

### Exercise 8.1: LoRA Rank Experiment

Finetune a model with LoRA using ranks: 1, 4, 8, 16, 32. For each:
- Count trainable parameters
- Measure training time per epoch
- Record final task accuracy

Plot the trade-off between parameters and performance.

### Exercise 8.2: KV Cache Benchmark

Benchmark text generation with and without KV cache for sequence lengths: 50, 100, 200, 500 tokens. Plot generation time vs. sequence length for both approaches.

### Exercise 8.3: LoRA Module Selection

Compare applying LoRA to:
1. Only Q and V projections
2. Q, K, V projections
3. Q, K, V, and output projections
4. All linear layers (including feed-forward)

Which gives the best performance per trainable parameter?

### Exercise 8.4: Mixed Precision Training

Train a model with:
1. Full float32
2. Mixed precision (float16)
3. bfloat16

Compare training speed, memory usage, and final loss.

### Exercise 8.5: Memory Profiling

Use `torch.cuda.max_memory_allocated()` to profile memory usage during training with different batch sizes and sequence lengths. Find the maximum configuration that fits in your GPU memory.

## Summary

| Technique | Benefit | Trade-off |
|-----------|---------|-----------|
| **LoRA** | 90%+ fewer trainable params | Slightly lower ceiling than full finetuning |
| **KV Cache** | 2-10x faster generation | More memory for cache |
| **Mixed Precision** | 2-3x faster training | Requires loss scaling |
| **Gradient Checkpointing** | Train larger models | ~30% slower |
| **Quantization** | 4x smaller models | Slight accuracy drop |

## Congratulations!

You've completed the tutorial! You now have a deep understanding of:
- How LLMs work under the hood
- How to build a GPT model from scratch
- How to pretrain and finetune language models
- Advanced optimization techniques used in production

### Where to Go Next

1. **Scale up**: Train on larger datasets with bigger models
2. **Experiment**: Try different architectures (Llama, Mistral style)
3. **Contribute**: Improve this tutorial or build your own projects
4. **Read**: Explore the references in the main README

---

**Reference**: Appendices D & E of "Build a Large Language Model (From Scratch)" by Sebastian Raschka, plus bonus materials from the [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) repository.
