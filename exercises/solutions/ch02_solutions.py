"""
Chapter 2 Solutions: Text Data & Tokenization

Reference implementations for Chapter 2 exercises.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import re
import torch
import torch.nn.functional as F
import tiktoken


# ---------------------------------------------------------------------------
# Exercise 2.1 Solution: Character-Level Tokenizer
# ---------------------------------------------------------------------------

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        self.vocab = {ch: idx for idx, ch in enumerate(chars)}
        self.int_to_char = {idx: ch for ch, idx in self.vocab.items()}

    def encode(self, text):
        return [self.vocab[ch] for ch in text]

    def decode(self, ids):
        return "".join([self.int_to_char[i] for i in ids])


def solution_2_1():
    print("Exercise 2.1 Solution: Character-Level Tokenizer")
    print("-" * 40)

    text = "Hello, world! This is a test."
    tokenizer = CharTokenizer(text)

    test_str = "Hello"
    ids = tokenizer.encode(test_str)
    decoded = tokenizer.decode(ids)

    print(f"Original: {test_str}")
    print(f"Encoded:  {ids}")
    print(f"Decoded:  {decoded}")
    print(f"Vocab size: {len(tokenizer.vocab)}")
    print(f"Vocab: {tokenizer.vocab}")

    assert decoded == test_str
    print("✓ Passed!")


# ---------------------------------------------------------------------------
# Exercise 2.2 Solution: Compare Tokenization Strategies
# ---------------------------------------------------------------------------

def solution_2_2():
    print("\nExercise 2.2 Solution: Compare Tokenization Strategies")
    print("-" * 40)

    text = "The quick brown fox jumps over the lazy dog."

    # Word-level
    word_tokens = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    word_tokens = [t.strip() for t in word_tokens if t.strip()]

    # Character-level
    char_tokens = list(text)

    # BPE
    bpe_tokenizer = tiktoken.get_encoding("gpt2")
    bpe_tokens = bpe_tokenizer.encode(text)

    print(f"Text: {text}")
    print(f"\nWord-level ({len(word_tokens)} tokens): {word_tokens}")
    print(f"\nCharacter-level ({len(char_tokens)} tokens): {char_tokens[:20]}...")
    print(f"\nBPE ({len(bpe_tokens)} tokens): {bpe_tokens}")
    print(f"BPE decoded: {[bpe_tokenizer.decode([t]) for t in bpe_tokens]}")

    print(f"\nCompression ratio (chars/BPE tokens): {len(char_tokens) / len(bpe_tokens):.2f}x")
    print("✓ Complete!")


# ---------------------------------------------------------------------------
# Exercise 2.3 Solution: Sliding Window Parameters
# ---------------------------------------------------------------------------

def solution_2_3():
    print("\nExercise 2.3 Solution: Sliding Window Parameters")
    print("-" * 40)

    token_ids = list(range(100))

    configs = [
        {"max_length": 8, "stride": 4},
        {"max_length": 8, "stride": 8},
        {"max_length": 16, "stride": 8},
        {"max_length": 16, "stride": 16},
        {"max_length": 32, "stride": 16},
    ]

    print(f"Total tokens: {len(token_ids)}")
    print()

    for cfg in configs:
        max_len = cfg["max_length"]
        stride = cfg["stride"]
        num_samples = (len(token_ids) - max_len) // stride + 1
        overlap = max_len - stride
        overlap_pct = (overlap / max_len) * 100 if max_len > 0 else 0

        print(f"max_length={max_len:3d}, stride={stride:3d}: "
              f"{num_samples:3d} samples, "
              f"overlap={overlap:3d} tokens ({overlap_pct:.0f}%)")

    print("\nKey insights:")
    print("- Smaller stride → more samples (more overlap)")
    print("- Larger max_length → fewer samples but more context per sample")
    print("- stride = max_length → no overlap (non-overlapping chunks)")
    print("✓ Complete!")


# ---------------------------------------------------------------------------
# Exercise 2.4 Solution: Custom Special Tokens
# ---------------------------------------------------------------------------

class ExtendedTokenizer:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        # Check for special tokens first
        special_tokens = ["<|startoftext|>", "<|endoftext|>", "<|padding|>", "<|unk|>"]
        
        result = []
        remaining = text
        
        while remaining:
            found_special = False
            for special in special_tokens:
                if remaining.startswith(special):
                    result.append(self.str_to_int[special])
                    remaining = remaining[len(special):].lstrip()
                    found_special = True
                    break
            
            if not found_special:
                # Regular tokenization
                match = re.match(r'([,.:;?_!"()\']|--|\s*|\S+)', remaining)
                if match:
                    token = match.group(1).strip()
                    if token:
                        if token in self.str_to_int:
                            result.append(self.str_to_int[token])
                        else:
                            result.append(self.str_to_int["<|unk|>"])
                    remaining = remaining[match.end():]
                else:
                    break
        
        return result

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text


def solution_2_4():
    print("\nExercise 2.4 Solution: Custom Special Tokens")
    print("-" * 40)

    text = "Hello world. How are you?"
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    all_words = sorted(set(preprocessed))
    all_words.extend(["<|unk|>", "<|startoftext|>", "<|endoftext|>", "<|padding|>"])
    vocab = {token: idx for idx, token in enumerate(all_words)}

    tokenizer = ExtendedTokenizer(vocab)

    test = "<|startoftext|> Hello world <|endoftext|>"
    ids = tokenizer.encode(test)
    decoded = tokenizer.decode(ids)

    print(f"Original: {test}")
    print(f"Encoded:  {ids}")
    print(f"Decoded:  {decoded}")
    print(f"\nSpecial token IDs:")
    for token in ["<|startoftext|>", "<|endoftext|>", "<|padding|>", "<|unk|>"]:
        print(f"  {token}: {vocab[token]}")

    print("✓ Complete!")


# ---------------------------------------------------------------------------
# Exercise 2.5 Solution: Embedding Visualization
# ---------------------------------------------------------------------------

def solution_2_5():
    print("\nExercise 2.5 Solution: Embedding Visualization")
    print("-" * 40)

    vocab_size = 100
    emb_dim = 16

    torch.manual_seed(42)
    embedding = torch.nn.Embedding(vocab_size, emb_dim)

    # Get embeddings for some tokens
    token_ids = torch.tensor([1, 5, 10, 42, 99])
    embeddings = embedding(token_ids)

    print(f"Embedding layer: vocab_size={vocab_size}, emb_dim={emb_dim}")
    print(f"Token IDs: {token_ids.tolist()}")
    print(f"Embeddings shape: {embeddings.shape}")

    # Compute pairwise cosine similarity
    print("\nPairwise cosine similarity:")
    norm_emb = F.normalize(embeddings, p=2, dim=1)
    similarity = norm_emb @ norm_emb.T

    print("     " + " ".join(f"{t:>6d}" for t in token_ids.tolist()))
    for i, tid in enumerate(token_ids.tolist()):
        row = " ".join(f"{similarity[i, j]:6.3f}" for j in range(len(token_ids)))
        print(f"{tid:4d}  {row}")

    # Statistics
    print(f"\nEmbedding statistics:")
    print(f"  Mean: {embeddings.mean():.4f}")
    print(f"  Std:  {embeddings.std():.4f}")
    print(f"  Min:  {embeddings.min():.4f}")
    print(f"  Max:  {embeddings.max():.4f}")

    print("✓ Complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 2 Solutions: Text Data & Tokenization")
    print("=" * 60)

    solution_2_1()
    solution_2_2()
    solution_2_3()
    solution_2_4()
    solution_2_5()

    print("\n" + "=" * 60)
    print("All Chapter 2 solutions displayed!")
    print("=" * 60)
