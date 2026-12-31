"""
Unit tests for the generation module.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import tiktoken
from code.model import GPTModel, GPT_CONFIG_SMALL
from code.generation import (
    generate_text_simple, generate_text_temperature,
    generate_text_top_p, generate_with_prompt
)


@pytest.fixture
def model():
    torch.manual_seed(42)
    m = GPTModel(GPT_CONFIG_SMALL)
    m.eval()
    return m


@pytest.fixture
def tokenizer():
    return tiktoken.get_encoding("gpt2")


@pytest.fixture
def start_idx():
    return torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (1, 5))


class TestGreedyGeneration:
    def test_output_length(self, model, start_idx):
        max_new = 10
        out = generate_text_simple(
            model, start_idx, max_new, GPT_CONFIG_SMALL["context_length"]
        )
        assert out.shape == (1, 5 + max_new)

    def test_deterministic(self, model, start_idx):
        out1 = generate_text_simple(model, start_idx, 5, GPT_CONFIG_SMALL["context_length"])
        out2 = generate_text_simple(model, start_idx, 5, GPT_CONFIG_SMALL["context_length"])
        assert torch.equal(out1, out2)

    def test_preserves_input(self, model, start_idx):
        original = start_idx.clone()
        out = generate_text_simple(model, start_idx, 5, GPT_CONFIG_SMALL["context_length"])
        assert torch.equal(out[:, :5], original)


class TestTemperatureGeneration:
    def test_output_shape(self, model, start_idx):
        out = generate_text_temperature(
            model, start_idx, 10, GPT_CONFIG_SMALL["context_length"],
            temperature=0.8, top_k=25
        )
        assert out.shape[0] == 1
        assert out.shape[1] <= 15

    def test_zero_temperature_is_greedy(self, model, start_idx):
        out_temp = generate_text_temperature(
            model, start_idx, 5, GPT_CONFIG_SMALL["context_length"],
            temperature=0.0
        )
        out_greedy = generate_text_simple(
            model, start_idx, 5, GPT_CONFIG_SMALL["context_length"]
        )
        assert torch.equal(out_temp, out_greedy)

    def test_top_k_filtering(self, model, start_idx):
        # With top_k=1, should be deterministic (only one choice)
        out1 = generate_text_temperature(
            model, start_idx, 5, GPT_CONFIG_SMALL["context_length"],
            temperature=1.0, top_k=1
        )
        out2 = generate_text_temperature(
            model, start_idx, 5, GPT_CONFIG_SMALL["context_length"],
            temperature=1.0, top_k=1
        )
        assert torch.equal(out1, out2)


class TestTopPGeneration:
    def test_output_shape(self, model, start_idx):
        out = generate_text_top_p(
            model, start_idx, 10, GPT_CONFIG_SMALL["context_length"],
            temperature=0.8, top_p=0.9
        )
        assert out.shape[0] == 1
        assert out.shape[1] <= 15

    def test_top_p_extreme(self, model, start_idx):
        # top_p close to 0 should be near-greedy
        out = generate_text_top_p(
            model, start_idx, 5, GPT_CONFIG_SMALL["context_length"],
            temperature=1.0, top_p=0.01
        )
        assert out.shape[1] <= 10


class TestHighLevelGeneration:
    def test_generate_with_prompt(self, model, tokenizer):
        result = generate_with_prompt(
            model, tokenizer, "Hello", max_new_tokens=5,
            context_size=GPT_CONFIG_SMALL["context_length"],
            temperature=0.8, top_k=25
        )
        assert isinstance(result, str)
        assert len(result) > len("Hello")

    def test_prompt_preserved(self, model, tokenizer):
        prompt = "Hello world"
        result = generate_with_prompt(
            model, tokenizer, prompt, max_new_tokens=5,
            context_size=GPT_CONFIG_SMALL["context_length"]
        )
        assert prompt in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
