"""
Chapter 2 Example: Tokenization and Data Loading

Run this script to see tokenization in action.
Usage: python tokenizer_example.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import tiktoken
from code.tokenizer import (
    SimpleTokenizerV1, SimpleTokenizerV2, build_vocab,
    GPTDatasetV1, create_dataloader_v1
)


def main():
    print("=" * 60)
    print("Chapter 2: Text Data & Tokenization Examples")
    print("=" * 60)

    # Load sample text
    data_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample_texts", "the_verdict.txt"
    )
    with open(data_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    print(f"\nLoaded text: {len(raw_text)} characters")
    print(f"First 100 chars: {raw_text[:100]}...")

    # --- Part 1: Simple Tokenizer ---
    print("\n" + "-" * 40)
    print("Part 1: Simple Regex-Based Tokenizer")
    print("-" * 40)

    vocab = build_vocab(raw_text)
    tokenizer = SimpleTokenizerV2(vocab)

    test_text = '"It\'s the last he painted, you know,"'
    ids = tokenizer.encode(test_text)
    decoded = tokenizer.decode(ids)

    print(f"Original: {test_text}")
    print(f"Encoded:  {ids}")
    print(f"Decoded:  {decoded}")
    print(f"Vocab size: {len(vocab)}")

    # --- Part 2: BPE Tokenizer (tiktoken) ---
    print("\n" + "-" * 40)
    print("Part 2: BPE Tokenizer (tiktoken GPT-2)")
    print("-" * 40)

    bpe_tokenizer = tiktoken.get_encoding("gpt2")
    test_text = "Hello, world! This is a test of the BPE tokenizer."
    ids = bpe_tokenizer.encode(test_text)
    decoded = bpe_tokenizer.decode(ids)

    print(f"Original: {test_text}")
    print(f"Encoded:  {ids}")
    print(f"Decoded:  {decoded}")
    print(f"Vocab size: {bpe_tokenizer.n_vocab}")
    print(f"Num tokens: {len(ids)} (vs {len(test_text)} characters)")

    # --- Part 3: Dataset and DataLoader ---
    print("\n" + "-" * 40)
    print("Part 3: Dataset and DataLoader")
    print("-" * 40)

    dataloader = create_dataloader_v1(
        raw_text, batch_size=4, max_length=8, stride=4, shuffle=False
    )

    print(f"Number of batches: {len(dataloader)}")
    print("\nFirst 3 batches:")

    for i, (inputs, targets) in enumerate(dataloader):
        if i >= 3:
            break
        print(f"\n  Batch {i}:")
        print(f"    Input shape:  {inputs.shape}")
        print(f"    Target shape: {targets.shape}")
        print(f"    Input[0]:  {bpe_tokenizer.decode(inputs[0].tolist())}")
        print(f"    Target[0]: {bpe_tokenizer.decode(targets[0].tolist())}")

    # --- Part 4: Token Embeddings ---
    print("\n" + "-" * 40)
    print("Part 4: Token and Position Embeddings")
    print("-" * 40)

    vocab_size = bpe_tokenizer.n_vocab
    emb_dim = 256
    context_length = 8

    token_emb_layer = torch.nn.Embedding(vocab_size, emb_dim)
    pos_emb_layer = torch.nn.Embedding(context_length, emb_dim)

    # Get a batch
    for inputs, targets in dataloader:
        batch_size, seq_len = inputs.shape

        token_embeddings = token_emb_layer(inputs)
        positions = torch.arange(seq_len)
        position_embeddings = pos_emb_layer(positions)

        combined = token_embeddings + position_embeddings

        print(f"Input IDs shape:      {inputs.shape}")
        print(f"Token embeddings:     {token_embeddings.shape}")
        print(f"Position embeddings:  {position_embeddings.shape}")
        print(f"Combined embeddings:  {combined.shape}")
        break

    print("\n" + "=" * 60)
    print("Chapter 2 examples complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
