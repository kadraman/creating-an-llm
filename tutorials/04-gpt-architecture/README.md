# Chapter 4: Implementing a GPT Model from Scratch

## What You'll Learn

- How to assemble all components into a complete GPT model
- Layer normalization and why it matters
- GELU activation function
- Feed-forward networks in transformers
- Residual (shortcut) connections
- Building the full transformer block
- Text generation with the complete model

## Architecture Overview

In the previous chapters, we built:
- **Chapter 2**: Tokenization and data loading
- **Chapter 3**: Attention mechanisms

Now we'll assemble everything into a complete GPT model:

```
┌─────────────────────────────────────────────────────────────┐
│                         GPT Model                            │
│                                                              │
│  Input: token IDs (batch_size, seq_len)                      │
│     │                                                        │
│     ▼                                                        │
│  ┌──────────────────┐                                        │
│  │ Token Embedding  │──┐                                     │
│  └──────────────────┘  │                                     │
│                        ├──→ Add ──→ Dropout                  │
│  ┌──────────────────┐  │                                     │
│  │ Position Embed.  │──┘                                     │
│  └──────────────────┘                                        │
│     │                                                        │
│     ▼                                                        │
│  ┌──────────────────────────────────────────────────────┐    │
│  │              Transformer Block × N                    │    │
│  │  ┌────────────────────────────────────────────────┐  │    │
│  │  │  LayerNorm → MultiHeadAttention → Dropout → +  │  │    │
│  │  ├────────────────────────────────────────────────┤  │    │
│  │  │  LayerNorm → FeedForward → Dropout → +         │  │    │
│  │  └────────────────────────────────────────────────┘  │    │
│  └──────────────────────────────────────────────────────┘    │
│     │                                                        │
│     ▼                                                        │
│  ┌──────────────────┐                                        │
│  │   Final LayerNorm │                                       │
│  └──────────────────┘                                        │
│     │                                                        │
│     ▼                                                        │
│  ┌──────────────────┐                                        │
│  │  Output Head     │  (Linear: emb_dim → vocab_size)        │
│  └──────────────────┘                                        │
│     │                                                        │
│     ▼                                                        │
│  Output: logits (batch_size, seq_len, vocab_size)            │
└─────────────────────────────────────────────────────────────┘
```

## Building Block 1: Layer Normalization

**Layer normalization** normalizes inputs across the feature dimension, stabilizing training:

```python
import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift
```

**Why layer norm?**
- Stabilizes training by normalizing activations
- Allows higher learning rates
- Reduces sensitivity to initialization
- `scale` and `shift` are learnable parameters that let the model undo normalization if needed

**Layer Norm vs Batch Norm:**

| Feature | Layer Norm | Batch Norm |
|---------|-----------|------------|
| Normalizes across | Features | Batch |
| Works with | Any batch size | Large batches | 
| Used in | Transformers | CNNs |
| Sequence dependent | No | Yes |

## Building Block 2: GELU Activation

**GELU** (Gaussian Error Linear Unit) is a smooth activation function used in transformers:

```python
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))
```

**GELU vs ReLU:**

```
     │                                    │
  2  │        ╱‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾ 2 │      ╱‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
     │       ╱                            │     ╱
  0  │──────╱────────────────────────  0  │────╱─────────────────────────
     │     ╱                              │   ╱
 -2  │    ╱                               │  ╱
     │                                    │ ╱
     └─────────────────────────────────   └──────────────────────────────
              ReLU                                  GELU

- ReLU: Hard cutoff at 0, zero gradient for negative inputs
- GELU: Smooth, non-zero gradient for negative inputs, often works better
```

## Building Block 3: Feed-Forward Network

Each transformer block contains a position-wise feed-forward network:

```python
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),  # Expand
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),   # Project back
        )

    def forward(self, x):
        return self.layers(x)
```

**Why expand by 4x?**
- Increases model capacity
- The expansion/projection pattern is standard in transformers
- GPT-2 uses `4 * emb_dim` as the inner dimension

## Building Block 4: Transformer Block

Now we combine attention and feed-forward with residual connections:

```python
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Attention block with residual connection
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Residual connection

        # Feed-forward block with residual connection
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Residual connection

        return x
```

**The residual connection:**

```
     │
     ├──→ [LayerNorm → Attention → Dropout] ──→ (+) ──→
     │                                            ▲
     └────────────────────────────────────────────┘
              (shortcut/residual)
```

**Why residual connections?**
- Enable training of very deep networks (100+ layers)
- Help gradient flow during backpropagation
- Allow the model to learn incremental changes rather than complete transformations

## Building Block 5: Complete GPT Model

```python
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
```

## Model Configurations

```python
# GPT-2 Small (124M parameters)
GPT_CONFIG_124M = {
    "vocab_size": 50257,     # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,          # Embedding dimension
    "n_heads": 12,           # Number of attention heads
    "n_layers": 12,          # Number of layers
    "drop_rate": 0.1,        # Dropout rate
    "qkv_bias": False        # Query-Key-Value bias
}

# Small config for learning/testing
GPT_CONFIG_SMALL = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
}
```

## Text Generation

### Greedy Decoding

```python
def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        # Crop context if needed
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        # Focus on last token only
        logits = logits[:, -1, :]

        # Greedy: pick highest probability token
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        # Append to sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx
```

### Temperature Scaling and Top-k Sampling

```python
def generate_text_temperature(model, idx, max_new_tokens, context_size,
                              temperature=1.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]

        # Top-k filtering
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits
            )

        # Temperature scaling
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and idx_next.item() == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx
```

**Temperature effects:**

| Temperature | Effect | Use Case |
|------------|--------|----------|
| 0.0 | Greedy (argmax) | Deterministic output |
| 0.1 - 0.5 | Very focused | Factual Q&A |
| 0.7 - 1.0 | Balanced | General text |
| 1.5 - 2.0 | Creative | Story writing |

## Putting It All Together

```python
import torch
import tiktoken

# 1. Configure model
cfg = GPT_CONFIG_SMALL

# 2. Create model
torch.manual_seed(123)
model = GPTModel(cfg)

# 3. Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# 4. Test forward pass
batch_size, seq_len = 2, 16
dummy_input = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len))
logits = model(dummy_input)
print(f"Input shape: {dummy_input.shape}")
print(f"Output shape: {logits.shape}")

# 5. Generate text
tokenizer = tiktoken.get_encoding("gpt2")
start_context = "Hello, I am"
encoded = tokenizer.encode(start_context)
encoded_tensor = torch.tensor(encoded).unsqueeze(0)

model.eval()
out = generate_text_simple(
    model=model,
    idx=encoded_tensor,
    max_new_tokens=20,
    context_size=cfg["context_length"]
)
decoded = tokenizer.decode(out.squeeze(0).tolist())
print(f"Generated text: {decoded}")
```

## Exercises

### Exercise 4.1: Parameter Counting

Calculate the number of parameters in each component of GPT-2 Small (124M):
- Token embeddings
- Position embeddings
- Each transformer block (attention + feed-forward)
- Output head

Verify that the total matches ~124M.

### Exercise 4.2: Different Architectures

Create and compare three model configurations:
1. **Wide**: Large emb_dim, few layers
2. **Deep**: Small emb_dim, many layers
3. **Balanced**: Standard GPT-2 ratio

For each, measure:
- Total parameters
- Forward pass time
- Memory usage

### Exercise 4.3: Pre-Layer Norm vs Post-Layer Norm

The implementation above uses **Pre-Layer Norm** (normalize before attention/FF). Implement **Post-Layer Norm** (normalize after the residual addition) and compare training stability.

```
Pre-LN:  x → LN → Attn → + → LN → FF → +
Post-LN: x → Attn → + → LN → FF → + → LN
```

### Exercise 4.4: Weight Tying

Implement **weight tying** where the token embedding matrix is shared with the output projection layer. This reduces parameters and often improves performance.

**Hint**: Set `self.out_head.weight = self.tok_emb.weight`

### Exercise 4.5: Generate with Different Strategies

Using an untrained model, compare the output of:
1. Greedy decoding
2. Temperature=0.7 with top_k=50
3. Temperature=1.5 with top_k=50
4. Temperature=0.7 with top_p=0.9 (nucleus sampling)

Observe how random the outputs are (they'll be gibberish since the model is untrained, but the patterns should differ).

## Summary

- **Layer Norm** stabilizes training by normalizing activations
- **GELU** provides smooth, non-linear activation
- **Feed-forward networks** expand and project features
- **Residual connections** enable deep network training
- **Transformer blocks** combine attention and feed-forward layers
- The complete **GPT model** stacks embeddings, transformer blocks, and output projection
- **Text generation** can use greedy, temperature, top-k, or top-p sampling

## Next Steps

Continue to [Chapter 5: Pretraining](../05-pretraining/README.md) to train your model on real text data!

---

**Reference**: Chapter 4 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka
