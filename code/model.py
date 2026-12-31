"""
GPT model architecture for the LLM tutorial.

This module provides the complete GPT model implementation:
- LayerNorm: Custom layer normalization
- GELU: Gaussian Error Linear Unit activation
- FeedForward: Position-wise feed-forward network
- TransformerBlock: Single transformer block
- GPTModel: Complete GPT architecture
- generate_text_simple: Basic text generation

Reference: Chapter 4 of "Build a Large Language Model (From Scratch)"
"""

import torch
import torch.nn as nn
from code.attention import MultiHeadAttention


class LayerNorm(nn.Module):
    """Custom Layer Normalization implementation.

    Normalizes inputs across the feature dimension and applies
    learnable scale and shift parameters.
    """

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


class GELU(nn.Module):
    """Gaussian Error Linear Unit activation function.

    A smooth approximation of ReLU that often works better for transformers.
    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    """Position-wise feed-forward network.

    Consists of two linear layers with a GELU activation in between.
    The inner dimension is typically 4x the embedding dimension.
    """

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Single transformer block.

    Architecture:
        x -> LayerNorm -> MultiHeadAttention -> Dropout -> Add & Norm
          -> LayerNorm -> FeedForward -> Dropout -> Add & Norm
    """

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
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # (batch_size, num_tokens, emb_dim)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Residual connection

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Residual connection

        return x


class GPTModel(nn.Module):
    """Complete GPT model architecture.

    Architecture:
        Token Embedding + Position Embedding
        -> Dropout
        -> N x Transformer Blocks
        -> Final LayerNorm
        -> Output Head (linear projection to vocabulary)
    """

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
        """
        Args:
            in_idx: Token indices of shape (batch_size, seq_len)

        Returns:
            Logits of shape (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """Generate text using greedy decoding.

    Args:
        model: GPTModel instance
        idx: Starting token indices of shape (batch_size, seq_len)
        max_new_tokens: Number of tokens to generate
        context_size: Maximum context window size

    Returns:
        Extended token indices of shape (batch_size, seq_len + max_new_tokens)
    """
    for _ in range(max_new_tokens):
        # Crop context if it exceeds supported size
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        # Focus on last time step: (batch, n_tokens, vocab_size) -> (batch, vocab_size)
        logits = logits[:, -1, :]

        # Greedy: get token with highest logit
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append to sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def generate_text_temperature(model, idx, max_new_tokens, context_size,
                              temperature=1.0, top_k=None, eos_id=None):
    """Generate text with temperature scaling and top-k sampling.

    Args:
        model: GPTModel instance
        idx: Starting token indices of shape (batch_size, seq_len)
        max_new_tokens: Number of tokens to generate
        context_size: Maximum context window size
        temperature: Sampling temperature (1.0 = no change, <1 = more focused, >1 = more random)
        top_k: If set, only sample from top k most likely tokens
        eos_id: End-of-sequence token ID to stop generation

    Returns:
        Extended token indices
    """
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
            # Greedy decoding when temperature is 0
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        # Stop if EOS token is generated
        if eos_id is not None and idx_next.item() == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


# GPT-2 model configurations
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

GPT_CONFIG_355M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 24,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

GPT_CONFIG_774M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 1280,
    "n_heads": 20,
    "n_layers": 36,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

GPT_CONFIG_1558M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 1600,
    "n_heads": 25,
    "n_layers": 48,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

# Small config for testing and learning
GPT_CONFIG_SMALL = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 128,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


def count_parameters(model):
    """Count the total number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Example usage and demonstration
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(123)

    print("=" * 60)
    print("GPT Model Architecture Demo")
    print("=" * 60)

    # Create a small model for demonstration
    cfg = GPT_CONFIG_SMALL
    model = GPTModel(cfg)

    total_params = count_parameters(model)
    print(f"\nModel configuration: {cfg}")
    print(f"Total parameters: {total_params:,}")

    # Test forward pass
    print("\n" + "-" * 40)
    print("Forward Pass Test")
    print("-" * 40)

    batch_size = 2
    seq_len = 16
    dummy_input = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len))

    logits = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"Expected: (batch_size={batch_size}, seq_len={seq_len}, vocab_size={cfg['vocab_size']})")

    # Test text generation
    print("\n" + "-" * 40)
    print("Text Generation Test (Greedy)")
    print("-" * 40)

    model.eval()
    start_idx = torch.randint(0, cfg["vocab_size"], (1, 5))
    print(f"Start tokens: {start_idx.tolist()}")

    generated = generate_text_simple(
        model, start_idx, max_new_tokens=10, context_size=cfg["context_length"]
    )
    print(f"Generated shape: {generated.shape}")
    print(f"Generated tokens: {generated.tolist()}")

    # Test temperature-based generation
    print("\n" + "-" * 40)
    print("Text Generation Test (Temperature + Top-k)")
    print("-" * 40)

    generated_temp = generate_text_temperature(
        model, start_idx, max_new_tokens=10,
        context_size=cfg["context_length"],
        temperature=0.8, top_k=25
    )
    print(f"Generated shape: {generated_temp.shape}")

    print("\n" + "=" * 60)
    print("GPT Model demonstration complete!")
    print("=" * 60)
