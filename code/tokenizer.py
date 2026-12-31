"""
Tokenization utilities for the LLM tutorial.

This module provides:
- SimpleTokenizerV1: A basic regex-based tokenizer for education
- SimpleTokenizerV2: Extended version with special tokens
- GPTDatasetV1: PyTorch Dataset for language modeling
- create_dataloader_v1: Factory function for DataLoader

Reference: Chapter 2 of "Build a Large Language Model (From Scratch)"
"""

import re
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


class SimpleTokenizerV1:
    """A simple regex-based tokenizer for educational purposes.

    This tokenizer splits text on whitespace and punctuation.
    It builds a vocabulary from the training text.

    Note: This is for learning only. Production systems use BPE
    tokenizers like tiktoken's GPT-2 encoding.
    """

    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        """Convert text to token IDs."""
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        ids = []
        for item in preprocessed:
            if item in self.str_to_int:
                ids.append(self.str_to_int[item])
            else:
                # Unknown token - in V1 we just skip or raise
                raise KeyError(f"Token '{item}' not in vocabulary")
        return ids

    def decode(self, ids):
        """Convert token IDs back to text."""
        text = " ".join([self.int_to_str[i] for i in ids])
        # Clean up spacing before punctuation
        text = re.sub(r'\s+([,.?!”()\'])', r'\1', text)
        return text


class SimpleTokenizerV2:
    """Extended tokenizer with support for special tokens.

    Adds <|unk|> for unknown words and <|endoftext|> for document boundaries.
    """

    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>"
            for item in preprocessed
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!”()\'])', r'\1', text)
        return text


def build_vocab(text):
    """Build a vocabulary from text.

    Args:
        text: Raw text string

    Returns:
        dict mapping tokens to integer IDs
    """
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    all_words = sorted(set(preprocessed))
    # Add special tokens
    all_words.extend(["<|unk|>", "<|endoftext|>"])
    vocab = {token: integer for integer, token in enumerate(all_words)}
    return vocab


class GPTDatasetV1(Dataset):
    """PyTorch Dataset for GPT-style language modeling.

    Uses a sliding window approach to create input-target pairs
    from a continuous text corpus.

    Args:
        txt: Raw text string
        tokenizer: Tokenizer with encode() method
        max_length: Maximum sequence length for each sample
        stride: Step size for the sliding window
    """

    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    """Create a DataLoader for GPT training.

    Args:
        txt: Raw text string
        batch_size: Number of samples per batch
        max_length: Maximum sequence length
        stride: Sliding window stride
        shuffle: Whether to shuffle data
        drop_last: Whether to drop the last incomplete batch
        num_workers: Number of worker processes for data loading

    Returns:
        DataLoader instance
    """
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    return dataloader


def create_dataloader_v2(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0,
                         tokenizer_name="gpt2"):
    """Create a DataLoader with configurable tokenizer.

    Same as v1 but allows specifying which tiktoken encoding to use.
    """
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    return dataloader


# ---------------------------------------------------------------------------
# Example usage and demonstration
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Sample text for demonstration
    with open("../data/sample_texts/the_verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    print("=" * 60)
    print("SimpleTokenizerV1 Demo")
    print("=" * 60)

    vocab = build_vocab(raw_text)
    tokenizer = SimpleTokenizerV1(vocab)

    text = '"It\'s the last he painted, you know,"'
    ids = tokenizer.encode(text)
    print(f"Text: {text}")
    print(f"IDs: {ids}")
    print(f"Decoded: {tokenizer.decode(ids)}")
    print(f"Vocab size: {len(vocab)}")

    print("\n" + "=" * 60)
    print("SimpleTokenizerV2 Demo (with special tokens)")
    print("=" * 60)

    vocab2 = build_vocab(raw_text)
    tokenizer2 = SimpleTokenizerV2(vocab2)

    text1 = "Hello, do you like tea?"
    text2 = "In the sunlit terraces of the palace."
    combined = text1 + " <|endoftext|> " + text2

    ids2 = tokenizer2.encode(combined)
    print(f"Text: {combined}")
    print(f"IDs: {ids2}")
    print(f"Decoded: {tokenizer2.decode(ids2)}")

    print("\n" + "=" * 60)
    print("GPTDatasetV1 Demo")
    print("=" * 60)

    import tiktoken
    bpe_tokenizer = tiktoken.get_encoding("gpt2")

    with open("../data/sample_texts/the_verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    dataloader = create_dataloader_v1(
        raw_text, batch_size=4, max_length=8, stride=4, shuffle=False
    )

    print("First 3 batches:")
    for i, (inputs, targets) in enumerate(dataloader):
        if i >= 3:
            break
        print(f"\nBatch {i}:")
        print(f"  Input shape: {inputs.shape}")
        print(f"  Target shape: {targets.shape}")
        print(f"  Input[0]: {inputs[0].tolist()}")
        print(f"  Target[0]: {targets[0].tolist()}")
        print(f"  Decoded input[0]: {bpe_tokenizer.decode(inputs[0].tolist())}")
        print(f"  Decoded target[0]: {bpe_tokenizer.decode(targets[0].tolist())}")
