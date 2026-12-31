"""
Chapter 4 Exercises: GPT Model Architecture
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn


def exercise_4_1():
    """Parameter Counting: Calculate parameters in each GPT-2 Small component."""
    print("Exercise 4.1: Parameter Counting")
    print("-" * 40)

    cfg = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
    }

    # TODO: Calculate parameters for each component
    # Token embeddings: vocab_size * emb_dim
    tok_emb_params = 0  # TODO

    # Position embeddings: context_length * emb_dim
    pos_emb_params = 0  # TODO

    # Per transformer block:
    # - Attention: 4 * emb_dim^2 (Q, K, V, out_proj)
    # - Feed-forward: 8 * emb_dim^2 (expand 4x + project back)
    # - Layer norms: 4 * emb_dim (2 norms * scale + shift)
    per_block_params = 0  # TODO

    # Output head: emb_dim * vocab_size
    out_head_params = 0  # TODO

    total = tok_emb_params + pos_emb_params + cfg["n_layers"] * per_block_params + out_head_params

    print(f"Token embeddings:    {tok_emb_params:,}")
    print(f"Position embeddings: {pos_emb_params:,}")
    print(f"Per transformer blk: {per_block_params:,}")
    print(f"All {cfg['n_layers']} blocks:     {cfg['n_layers'] * per_block_params:,}")
    print(f"Output head:         {out_head_params:,}")
    print(f"Total:               {total:,} ({total/1e6:.1f}M)")

    print("✓ Exercise 4.1 complete!")


def exercise_4_2():
    """Compare wide vs deep vs balanced architectures."""
    print("\nExercise 4.2: Architecture Comparison")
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

    for name, cfg in configs.items():
        model = GPTModel(cfg)
        params = count_parameters(model)

        # Time forward pass
        start = time.time()
        for _ in range(10):
            _ = model(x)
        elapsed = (time.time() - start) / 10 * 1000

        print(f"  {name:10s}: {params:>10,} params, {elapsed:.2f}ms/forward")

    print("✓ Exercise 4.2 complete!")


def exercise_4_3():
    """Implement Post-Layer Norm variant."""
    print("\nExercise 4.3: Pre-LN vs Post-LN")
    print("-" * 40)

    # TODO: Implement a Post-LN transformer block
    # Pre-LN:  x → LN → Attn → + → LN → FF → +
    # Post-LN: x → Attn → + → LN → FF → + → LN

    print("  Pre-LN:  x → LN → Attn → + → LN → FF → +")
    print("  Post-LN: x → Attn → + → LN → FF → + → LN")
    print("  (Implementation TODO - see solutions)")

    print("✓ Exercise 4.3 complete!")


def exercise_4_4():
    """Implement weight tying."""
    print("\nExercise 4.4: Weight Tying")
    print("-" * 40)

    from code.model import GPTModel, GPT_CONFIG_SMALL, count_parameters

    model = GPTModel(GPT_CONFIG_SMALL)
    original_params = count_parameters(model)

    # TODO: Implement weight tying
    # Share token embedding weights with output head
    # model.out_head.weight = model.tok_emb.weight

    print(f"  Original parameters: {original_params:,}")
    print(f"  (Weight tying would save {GPT_CONFIG_SMALL['vocab_size'] * GPT_CONFIG_SMALL['emb_dim']:,} params)")

    print("✓ Exercise 4.4 complete!")


def exercise_4_5():
    """Compare generation strategies."""
    print("\nExercise 4.5: Generation Strategies")
    print("-" * 40)

    from code.model import GPTModel, GPT_CONFIG_SMALL, generate_text_simple, generate_text_temperature
    import tiktoken

    torch.manual_seed(42)
    model = GPTModel(GPT_CONFIG_SMALL)
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "Once upon a time"
    encoded = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)

    strategies = [
        ("Greedy", {"temperature": 0.0}),
        ("Temp=0.7, top_k=25", {"temperature": 0.7, "top_k": 25}),
        ("Temp=1.5, top_k=50", {"temperature": 1.5, "top_k": 50}),
    ]

    for name, kwargs in strategies:
        out = generate_text_temperature(
            model, encoded, max_new_tokens=10,
            context_size=GPT_CONFIG_SMALL["context_length"],
            **kwargs
        )
        decoded = tokenizer.decode(out.squeeze(0).tolist())
        print(f"  {name:20s}: ...{decoded[len(prompt):]}")

    print("✓ Exercise 4.5 complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 4 Exercises: GPT Model Architecture")
    print("=" * 60)
    exercise_4_1()
    exercise_4_2()
    exercise_4_3()
    exercise_4_4()
    exercise_4_5()
    print("\n" + "=" * 60)
    print("All Chapter 4 exercises completed!")
    print("=" * 60)
