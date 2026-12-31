"""
Chapter 4 Solutions: GPT Model Architecture
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import torch.nn as nn


def solution_4_1():
    print("Exercise 4.1 Solution: Parameter Counting")
    print("-" * 40)

    cfg = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
    }

    d = cfg["emb_dim"]
    V = cfg["vocab_size"]
    L = cfg["context_length"]
    N = cfg["n_layers"]

    tok_emb = V * d
    pos_emb = L * d

    # Per block:
    # Attention: Q,K,V projections (3 * d * d) + out_proj (d * d) = 4 * d^2
    # FF: expand (d * 4d) + project (4d * d) = 8 * d^2
    # LayerNorms: 2 * (d + d) = 4 * d
    attn_params = 4 * d * d
    ff_params = 8 * d * d
    ln_params = 4 * d
    per_block = attn_params + ff_params + ln_params

    out_head = d * V  # No bias

    total = tok_emb + pos_emb + N * per_block + out_head

    print(f"Token embeddings:    {tok_emb:>12,}")
    print(f"Position embeddings: {pos_emb:>12,}")
    print(f"  Attention/block:   {attn_params:>12,}")
    print(f"  Feed-forward/blk:  {ff_params:>12,}")
    print(f"  LayerNorms/block:  {ln_params:>12,}")
    print(f"  Total/block:       {per_block:>12,}")
    print(f"All {N} blocks:       {N * per_block:>12,}")
    print(f"Output head:         {out_head:>12,}")
    print(f"{'Total:':>22s} {total:>12,} ({total/1e6:.1f}M)")

    print("\n  (Actual GPT-2 Small: ~124M, difference due to biases)")
    print("✓ Complete!")


def solution_4_2():
    print("\nExercise 4.2 Solution: Architecture Comparison")
    print("-" * 40)

    from code.model import GPTModel, count_parameters
    import time

    configs = {
        "Wide": {"vocab_size": 1000, "context_length": 64, "emb_dim": 256,
                  "n_heads": 8, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False},
        "Deep": {"vocab_size": 1000, "context_length": 64, "emb_dim": 64,
                  "n_heads": 4, "n_layers": 8, "drop_rate": 0.0, "qkv_bias": False},
        "Balanced": {"vocab_size": 1000, "context_length": 64, "emb_dim": 128,
                      "n_heads": 4, "n_layers": 4, "drop_rate": 0.0, "qkv_bias": False},
    }

    x = torch.randint(0, 1000, (2, 32))

    print(f"{'Config':>10s} {'Params':>12s} {'Time/forward':>14s} {'Params/M':>10s}")
    print("-" * 50)

    for name, cfg in configs.items():
        model = GPTModel(cfg)
        model.eval()
        params = count_parameters(model)

        with torch.no_grad():
            _ = model(x)  # Warmup
            start = time.time()
            for _ in range(20):
                _ = model(x)
            elapsed = (time.time() - start) / 20 * 1000

        print(f"{name:>10s} {params:>12,} {elapsed:>12.2f}ms {params/1e6:>9.2f}M")

    print("\n  Wide: More parallel capacity, faster per layer")
    print("  Deep: More sequential processing, better abstraction")
    print("  Balanced: Good trade-off (used by most LLMs)")
    print("✓ Complete!")


class PostLNTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from code.attention import MultiHeadAttention
        from code.model import FeedForward, LayerNorm

        self.att = MultiHeadAttention(
            cfg["emb_dim"], cfg["emb_dim"], cfg["context_length"],
            cfg["drop_rate"], cfg["n_heads"], cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Post-LN: normalize AFTER residual addition
        shortcut = x
        x = self.att(x)
        x = self.drop(x)
        x = self.norm1(x + shortcut)  # LN after residual

        shortcut = x
        x = self.ff(x)
        x = self.drop(x)
        x = self.norm2(x + shortcut)  # LN after residual

        return x


def solution_4_3():
    print("\nExercise 4.3 Solution: Pre-LN vs Post-LN")
    print("-" * 40)

    from code.model import TransformerBlock

    cfg = {
        "emb_dim": 64, "context_length": 32, "n_heads": 4,
        "drop_rate": 0.1, "qkv_bias": False,
    }

    x = torch.randn(2, 16, 64)

    pre_ln = TransformerBlock(cfg)
    post_ln = PostLNTransformerBlock(cfg)

    pre_ln.eval()
    post_ln.eval()

    with torch.no_grad():
        out_pre = pre_ln(x)
        out_post = post_ln(x)

    print(f"  Input shape:  {x.shape}")
    print(f"  Pre-LN output:  {out_pre.shape}, std={out_pre.std():.4f}")
    print(f"  Post-LN output: {out_post.shape}, std={out_post.std():.4f}")

    print("\n  Pre-LN (used in modern LLMs):")
    print("    - More stable training")
    print("    - Doesn't need LR warmup")
    print("    - Gradients flow better")
    print("  Post-LN (original transformer):")
    print("    - Can be unstable without warmup")
    print("    - Final output is normalized")
    print("✓ Complete!")


def solution_4_4():
    print("\nExercise 4.4 Solution: Weight Tying")
    print("-" * 40)

    from code.model import GPTModel, GPT_CONFIG_SMALL, count_parameters

    model = GPTModel(GPT_CONFIG_SMALL)
    original = count_parameters(model)

    # Apply weight tying
    model.out_head.weight = model.tok_emb.weight
    tied = count_parameters(model)

    savings = original - tied

    print(f"  Original parameters: {original:,}")
    print(f"  With weight tying:   {tied:,}")
    print(f"  Savings:             {savings:,} ({savings/original*100:.1f}%)")

    # Verify they share weights
    print(f"\n  Weights shared: {model.out_head.weight is model.tok_emb.weight}")
    print(f"  Shape: {model.out_head.weight.shape}")

    print("\n  Benefits:")
    print("    - Fewer parameters")
    print("    - Often improves performance")
    print("    - Used in GPT-2 and many modern LLMs")
    print("✓ Complete!")


def solution_4_5():
    print("\nExercise 4.5 Solution: Generation Strategies")
    print("-" * 40)

    from code.model import GPTModel, GPT_CONFIG_SMALL, generate_text_temperature
    import tiktoken

    torch.manual_seed(42)
    model = GPTModel(GPT_CONFIG_SMALL)
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "Once upon a time"
    encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)

    strategies = [
        ("Greedy", {"temperature": 0.0}),
        ("Temp=0.5, top_k=10", {"temperature": 0.5, "top_k": 10}),
        ("Temp=0.7, top_k=25", {"temperature": 0.7, "top_k": 25}),
        ("Temp=1.0, top_k=50", {"temperature": 1.0, "top_k": 50}),
        ("Temp=1.5, top_k=50", {"temperature": 1.5, "top_k": 50}),
    ]

    print(f"  Prompt: '{prompt}'")
    print(f"  (Untrained model - output is random but shows pattern differences)\n")

    for name, kwargs in strategies:
        out = generate_text_temperature(
            model, encoded, max_new_tokens=15,
            context_size=GPT_CONFIG_SMALL["context_length"],
            **kwargs
        )
        decoded = tokenizer.decode(out.squeeze(0).tolist())
        generated = decoded[len(prompt):]
        print(f"  {name:20s}: ...{generated[:60]}")

    print("\n  Lower temperature → more repetitive, focused")
    print("  Higher temperature → more diverse, chaotic")
    print("✓ Complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 4 Solutions: GPT Model Architecture")
    print("=" * 60)
    solution_4_1()
    solution_4_2()
    solution_4_3()
    solution_4_4()
    solution_4_5()
    print("\n" + "=" * 60)
    print("All Chapter 4 solutions displayed!")
    print("=" * 60)
