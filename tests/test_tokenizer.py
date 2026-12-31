"""
Unit tests for the tokenizer module.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import tiktoken
from code.tokenizer import (
    SimpleTokenizerV1, SimpleTokenizerV2, build_vocab,
    GPTDatasetV1, create_dataloader_v1
)


SAMPLE_TEXT = "Hello, world! This is a test. Hello again, world!"


class TestBuildVocab:
    def test_vocab_creation(self):
        vocab = build_vocab(SAMPLE_TEXT)
        assert isinstance(vocab, dict)
        assert len(vocab) > 0
        assert "<|unk|>" in vocab
        assert "<|endoftext|>" in vocab

    def test_vocab_unique_ids(self):
        vocab = build_vocab(SAMPLE_TEXT)
        ids = list(vocab.values())
        assert len(ids) == len(set(ids)), "Vocab IDs should be unique"


class TestSimpleTokenizerV1:
    def test_encode_decode_roundtrip(self):
        vocab = build_vocab(SAMPLE_TEXT)
        tokenizer = SimpleTokenizerV1(vocab)

        text = "Hello, world!"
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        assert decoded == text

    def test_encode_unknown_raises(self):
        vocab = build_vocab("Hello world")
        tokenizer = SimpleTokenizerV1(vocab)

        with pytest.raises(KeyError):
            tokenizer.encode("UnknownToken")


class TestSimpleTokenizerV2:
    def test_encode_decode_roundtrip(self):
        vocab = build_vocab(SAMPLE_TEXT)
        tokenizer = SimpleTokenizerV2(vocab)

        text = "Hello, world!"
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        assert decoded == text

    def test_unknown_token_handling(self):
        vocab = build_vocab("Hello world")
        tokenizer = SimpleTokenizerV2(vocab)

        ids = tokenizer.encode("Hello UnknownToken world")
        decoded = tokenizer.decode(ids)

        assert "<|unk|>" in decoded

    def test_special_tokens(self):
        vocab = build_vocab(SAMPLE_TEXT)
        tokenizer = SimpleTokenizerV2(vocab)

        text = "Hello <|endoftext|> world"
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        assert "<|endoftext|>" in decoded


class TestGPTDatasetV1:
    def test_dataset_length(self):
        tokenizer = tiktoken.get_encoding("gpt2")
        dataset = GPTDatasetV1(SAMPLE_TEXT * 10, tokenizer, max_length=8, stride=4)

        expected_len = (len(tokenizer.encode(SAMPLE_TEXT * 10)) - 8) // 4
        assert len(dataset) == expected_len

    def test_dataset_item_shapes(self):
        tokenizer = tiktoken.get_encoding("gpt2")
        dataset = GPTDatasetV1(SAMPLE_TEXT * 10, tokenizer, max_length=8, stride=4)

        input_ids, target_ids = dataset[0]
        assert input_ids.shape == (8,)
        assert target_ids.shape == (8,)

    def test_target_is_shifted_input(self):
        tokenizer = tiktoken.get_encoding("gpt2")
        dataset = GPTDatasetV1(SAMPLE_TEXT * 10, tokenizer, max_length=8, stride=4)

        input_ids, target_ids = dataset[0]
        # Target should be input shifted by 1
        assert torch.equal(input_ids[1:], target_ids[:-1])


class TestCreateDataloader:
    def test_dataloader_creation(self):
        dataloader = create_dataloader_v1(
            SAMPLE_TEXT * 20, batch_size=2, max_length=8, stride=4
        )
        assert dataloader is not None
        assert dataloader.batch_size == 2

    def test_dataloader_batch_shapes(self):
        dataloader = create_dataloader_v1(
            SAMPLE_TEXT * 20, batch_size=2, max_length=8, stride=4, shuffle=False
        )

        for inputs, targets in dataloader:
            assert inputs.shape == (2, 8)
            assert targets.shape == (2, 8)
            break

    def test_dataloader_drop_last(self):
        dataloader = create_dataloader_v1(
            SAMPLE_TEXT * 20, batch_size=3, max_length=8, stride=4,
            drop_last=True, shuffle=False
        )

        for inputs, targets in dataloader:
            assert inputs.shape[0] == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
