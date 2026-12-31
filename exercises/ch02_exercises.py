"""
Chapter 2 Exercises: Text Data & Tokenization

Complete each exercise below. Solutions are in solutions/ch02_solutions.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
import torch
import tiktoken


# ---------------------------------------------------------------------------
# Exercise 2.1: Build a Character-Level Tokenizer
# ---------------------------------------------------------------------------
# Create a tokenizer that splits text into individual characters.
# Build a vocabulary and implement encode/decode methods.

class CharTokenizer:
    def __init__(self, text):
        # TODO: Build character vocabulary from text
        # Hint: Use sorted(set(text)) to get unique characters
        self.vocab = {}
        self.int_to_char = {}
        pass

    def encode(self, text):
        # TODO: Convert text to list of character IDs
        pass

    def decode(self, ids):
        # TODO: Convert list of IDs back to text
        pass


def exercise_2_1():
    print("Exercise 2.1: Character-Level Tokenizer")
    print("-" * 40)

    text = "Hello, world! This is a test."
    tokenizer = CharTokenizer(text)

    # Test
    test_str = "Hello"
    ids = tokenizer.encode(test_str)
    decoded = tokenizer.decode(ids)

    print(f"Original: {test_str}")
    print(f"Encoded:  {ids}")
    print(f"Decoded:  {decoded}")
    print(f"Vocab size: {len(tokenizer.vocab)}")

    assert decoded == test_str, "Decode should match original!"
    print("✓ Exercise 2.1 passed!")


# ---------------------------------------------------------------------------
# Exercise 2.2: Compare Tokenization Strategies
# ---------------------------------------------------------------------------
# Tokenize the same sentence using word-level, character-level, and BPE.
# Compare the number of tokens produced.

def exercise_2_2():
    print("\nExercise 2.2: Compare Tokenization Strategies")
    print("-" * 40)

    text = "The quick brown fox jumps over the lazy dog."

    # TODO: Word-level tokenization
    # Hint: Use re.split() with whitespace and punctuation pattern
    word_tokens = []
    # word_tokens = ...

    # TODO: Character-level tokenization
    char_tokens = []
    # char_tokens = ...

    # TODO: BPE tokenization using tiktoken
    bpe_tokens = []
    # bpe_tokenizer = tiktoken.get_encoding("gpt2")
    # bpe_tokens = ...

    print(f"Text: {text}")
    print(f"Word-level tokens:  {len(word_tokens)} -> {word_tokens}")
    print(f"Character tokens:   {len(char_tokens)}")
    print(f"BPE tokens:         {len(bpe_tokens)}")

    print("\n✓ Exercise 2.2 complete!")


# ---------------------------------------------------------------------------
# Exercise 2.3: Sliding Window Parameters
# ---------------------------------------------------------------------------
# Experiment with different max_length and stride values.
# How do they affect the number of training samples?

def exercise_2_3():
    print("\nExercise 2.3: Sliding Window Parameters")
    print("-" * 40)

    # Simulate a token sequence
    token_ids = list(range(100))  # 100 tokens

    configs = [
        {"max_length": 8, "stride": 4},
        {"max_length": 8, "stride": 8},
        {"max_length": 16, "stride": 8},
        {"max_length": 16, "stride": 16},
    ]

    for cfg in configs:
        # TODO: Calculate number of samples
        # Hint: (len(token_ids) - max_length) // stride + 1
        num_samples = 0
        # num_samples = ...

        print(f"max_length={cfg['max_length']}, stride={cfg['stride']}: "
              f"{num_samples} samples")

    print("\n✓ Exercise 2.3 complete!")


# ---------------------------------------------------------------------------
# Exercise 2.4: Custom Special Tokens
# ---------------------------------------------------------------------------
# Extend SimpleTokenizerV2 to support <|startoftext|> and <|padding|> tokens.

class ExtendedTokenizer:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        # TODO: Implement encoding with support for special tokens
        # Handle <|startoftext|>, <|endoftext|>, <|padding|>, <|unk|>
        pass

    def decode(self, ids):
        # TODO: Implement decoding
        pass


def exercise_2_4():
    print("\nExercise 2.4: Custom Special Tokens")
    print("-" * 40)

    # Build vocab with special tokens
    text = "Hello world. How are you?"
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    all_words = sorted(set(preprocessed))
    all_words.extend(["<|unk|>", "<|startoftext|>", "<|endoftext|>", "<|padding|>"])
    vocab = {token: idx for idx, token in enumerate(all_words)}

    tokenizer = ExtendedTokenizer(vocab)

    # TODO: Test with special tokens
    test = "<|startoftext|> Hello world <|endoftext|>"
    # ids = tokenizer.encode(test)
    # print(f"Encoded: {ids}")

    print("✓ Exercise 2.4 complete!")


# ---------------------------------------------------------------------------
# Exercise 2.5: Embedding Visualization
# ---------------------------------------------------------------------------
# Create a small embedding layer and visualize the vectors.

def exercise_2_5():
    print("\nExercise 2.5: Embedding Visualization")
    print("-" * 40)

    vocab_size = 100
    emb_dim = 16

    # TODO: Create embedding layer
    embedding = None
    # embedding = torch.nn.Embedding(vocab_size, emb_dim)

    # TODO: Get embeddings for some token IDs
    token_ids = torch.tensor([1, 5, 10, 42, 99])
    # embeddings = embedding(token_ids)

    # TODO: Compute pairwise cosine similarity
    # Hint: Use torch.nn.functional.cosine_similarity

    print(f"Embedding shape: (vocab_size={vocab_size}, emb_dim={emb_dim})")
    print("✓ Exercise 2.5 complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 2 Exercises: Text Data & Tokenization")
    print("=" * 60)

    exercise_2_1()
    exercise_2_2()
    exercise_2_3()
    exercise_2_4()
    exercise_2_5()

    print("\n" + "=" * 60)
    print("All Chapter 2 exercises completed!")
    print("Check solutions/ch02_solutions.py for reference implementations.")
    print("=" * 60)
