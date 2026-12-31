"""
Unit tests for the model module.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
from code.model import (
    LayerNorm, GELU, FeedForward, TransformerBlock, GPTModel,
    GPT_CONFIG_SMALL, generate_text_simple, generate_text_temperature,
    count_parameters
)


class TestLayerNorm:
    def test_output_shape(self):
        ln = LayerNorm(8)
        x = torch.randn(2, 4, 8)
        out = ln(x)
        assert out.shape == x.shape

    def test_normalization(self):
        ln = LayerNorm(8)
        x = torch.randn(2, 4, 8) * 10 + 5
        out = ln(x)
        # After normalization, mean should be ~0 and std ~1 (before scale/shift)
        assert abs(out.mean().item()) < 2.0  # Loose check due to scale/shift

    def test_learnable_parameters(self):
        ln = LayerNorm(8)
        assert ln.scale.requires_grad
        assert ln.shift.requires_grad
        assert ln.scale.shape == (8,)
        assert ln.shift.shape == (8,)


class TestGELU:
    def test_output_shape(self):
        gelu = GELU()
        x = torch.randn(2, 4, 8)
        out = gelu(x)
        assert out.shape == x.shape

    def test_gelu_values(self):
        gelu = GELU()
        # GELU(0) should be 0
        assert abs(gelu(torch.tensor(0.0)).item()) < 1e-6
        # GELU(x) ≈ x for large positive x
        assert abs(gelu(torch.tensor(10.0)).item() - 10.0) < 0.1
        # GELU(x) ≈ 0 for large negative x
        assert abs(gelu(torch.tensor(-10.0)).item()) < 0.1


class TestFeedForward:
    def test_output_shape(self):
        cfg = {"emb_dim": 16}
        ff = FeedForward(cfg)
        x = torch.randn(2, 4, 16)
        out = ff(x)
        assert out.shape == x.shape

    def test_expansion_ratio(self):
        cfg = {"emb_dim": 16}
        ff = FeedForward(cfg)
        # First layer should expand to 4x
        assert ff.layers[0].out_features == 4 * 16
        # Last layer should project back
        assert ff.layers[2].out_features == 16


class TestTransformerBlock:
    def test_output_shape(self):
        cfg = {
            "emb_dim": 32,
            "context_length": 16,
            "n_heads": 4,
            "drop_rate": 0.0,
            "qkv_bias": False,
        }
        block = TransformerBlock(cfg)
        x = torch.randn(2, 8, 32)
        out = block(x)
        assert out.shape == x.shape

    def test_residual_connection(self):
        """Output should be different from input due to residual + processing."""
        cfg = {
            "emb_dim": 32,
            "context_length": 16,
            "n_heads": 4,
            "drop_rate": 0.0,
            "qkv_bias": False,
        }
        block = TransformerBlock(cfg)
        block.eval()
        x = torch.randn(2, 8, 32)
        out = block(x)
        assert not torch.allclose(out, x)


class TestGPTModel:
    def test_output_shape(self):
        model = GPTModel(GPT_CONFIG_SMALL)
        batch_size, seq_len = 2, 16
        x = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (batch_size, seq_len))
        out = model(x)
        expected_shape = (batch_size, seq_len, GPT_CONFIG_SMALL["vocab_size"])
        assert out.shape == expected_shape

    def test_parameter_count(self):
        model = GPTModel(GPT_CONFIG_SMALL)
        total = count_parameters(model)
        assert total > 0
        # Small config should have fewer than 20M params
        assert total < 20_000_000

    def test_forward_deterministic_in_eval(self):
        model = GPTModel(GPT_CONFIG_SMALL)
        model.eval()
        x = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (1, 8))

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2)


class TestGeneration:
    def test_generate_simple_shape(self):
        model = GPTModel(GPT_CONFIG_SMALL)
        model.eval()
        idx = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (1, 5))

        out = generate_text_simple(model, idx, max_new_tokens=10,
                                   context_size=GPT_CONFIG_SMALL["context_length"])
        assert out.shape == (1, 15)  # 5 + 10

    def test_generate_temperature_shape(self):
        model = GPTModel(GPT_CONFIG_SMALL)
        model.eval()
        idx = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (1, 5))

        out = generate_text_temperature(
            model, idx, max_new_tokens=10,
            context_size=GPT_CONFIG_SMALL["context_length"],
            temperature=0.8, top_k=25
        )
        assert out.shape[0] == 1
        assert out.shape[1] <= 15  # Could be less if EOS

    def test_generate_greedy_deterministic(self):
        model = GPTModel(GPT_CONFIG_SMALL)
        model.eval()
        idx = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (1, 5))

        out1 = generate_text_simple(model, idx, max_new_tokens=5,
                                    context_size=GPT_CONFIG_SMALL["context_length"])
        out2 = generate_text_simple(model, idx, max_new_tokens=5,
                                    context_size=GPT_CONFIG_SMALL["context_length"])

        assert torch.equal(out1, out2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
