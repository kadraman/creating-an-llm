"""
Chapter 4 Example: GPT Model Architecture

Run this script to build and test a complete GPT model.
Usage: python gpt_example.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import tiktoken
from code.model import (
    GPTModel, LayerNorm, GELU, FeedForward, TransformerBlock,
    GPT_CONFIG_SMALL, GPT_CONFIG_124M,
    generate_text_simple, generate_text_temperature,
    count_parameters
)
from code.utils import print_model_summary, set_seed


def main():
    set_seed(123)

    print("=" * 60)
    print("Chapter 4: GPT Model Architecture Examples")
    print("=" * 60)

    # --- Part 1: Individual Components ---
    print("\n" + "-" * 40)
    print("Part 1: Individual Building Blocks")
    print("-" * 40)

    # LayerNorm
    ln = LayerNorm(emb_dim=8)
    x = torch.randn(2, 4, 8)
    out = ln(x)
    print(f"LayerNorm: input {x.shape} -> output {out.shape}")
    print(f"  Output mean (should be ~0): {out.mean():.4f}")
    print(f"  Output std (should be ~1):  {out.std():.4f}")

    # GELU
    gelu = GELU()
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    print(f"\nGELU activation:")
    print(f"  Input:  {x.tolist()}")
    print(f"  Output: {gelu(x).detach().tolist()}")

    # FeedForward
    cfg = {"emb_dim": 16}
    ff = FeedForward(cfg)
    x = torch.randn(2, 4, 16)
    out = ff(x)
    print(f"\nFeedForward: input {x.shape} -> output {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in ff.parameters()):,}")

    # --- Part 2: Transformer Block ---
    print("\n" + "-" * 40)
    print("Part 2: Complete Transformer Block")
    print("-" * 40)

    block_cfg = {
        "emb_dim": 64,
        "context_length": 32,
        "n_heads": 4,
        "drop_rate": 0.1,
        "qkv_bias": False,
    }
    block = TransformerBlock(block_cfg)
    x = torch.randn(2, 16, 64)
    out = block(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {sum(p.numel() for p in block.parameters()):,}")

    # --- Part 3: Complete GPT Model (Small) ---
    print("\n" + "-" * 40)
    print("Part 3: Complete GPT Model (Small Config)")
    print("-" * 40)

    model = GPTModel(GPT_CONFIG_SMALL)
    print_model_summary(model, "GPT-Small")

    # Test forward pass
    batch_size, seq_len = 2, 16
    dummy_input = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (batch_size, seq_len))
    logits = model(dummy_input)
    print(f"\nForward pass test:")
    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Expected:     (2, 16, {GPT_CONFIG_SMALL['vocab_size']})")

    # --- Part 4: GPT-2 124M Configuration ---
    print("\n" + "-" * 40)
    print("Part 4: GPT-2 Small (124M) Configuration")
    print("-" * 40)

    model_124m = GPTModel(GPT_CONFIG_124M)
    total_params = count_parameters(model_124m)
    print(f"Configuration: {GPT_CONFIG_124M}")
    print(f"Total parameters: {total_params:,} ({total_params / 1e6:.1f}M)")

    # --- Part 5: Text Generation ---
    print("\n" + "-" * 40)
    print("Part 5: Text Generation (Untrained Model)")
    print("-" * 40)

    tokenizer = tiktoken.get_encoding("gpt2")
    model_small = GPTModel(GPT_CONFIG_SMALL)
    model_small.eval()

    start_context = "Hello, I am"
    encoded = tokenizer.encode(start_context)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)

    print(f"Prompt: {start_context}")
    print(f"Encoded: {encoded}")

    # Greedy generation
    print("\n  Greedy decoding:")
    out = generate_text_simple(
        model_small, encoded_tensor, max_new_tokens=15,
        context_size=GPT_CONFIG_SMALL["context_length"]
    )
    decoded = tokenizer.decode(out.squeeze(0).tolist())
    print(f"  Output: {decoded}")

    # Temperature generation
    print("\n  Temperature=0.7, top_k=25:")
    out = generate_text_temperature(
        model_small, encoded_tensor, max_new_tokens=15,
        context_size=GPT_CONFIG_SMALL["context_length"],
        temperature=0.7, top_k=25
    )
    decoded = tokenizer.decode(out.squeeze(0).tolist())
    print(f"  Output: {decoded}")

    print("\n  Temperature=1.5, top_k=50:")
    out = generate_text_temperature(
        model_small, encoded_tensor, max_new_tokens=15,
        context_size=GPT_CONFIG_SMALL["context_length"],
        temperature=1.5, top_k=50
    )
    decoded = tokenizer.decode(out.squeeze(0).tolist())
    print(f"  Output: {decoded}")

    print("\n  (Note: Output is gibberish because the model is untrained!)")
    print("  Continue to Chapter 5 to train the model.")

    print("\n" + "=" * 60)
    print("Chapter 4 examples complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
