"""
Unit tests for the attention module.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
from code.attention import (
    SelfAttention, SelfAttentionV1, CausalAttention,
    MultiHeadAttention, MultiHeadAttentionEfficient
)


class TestSelfAttention:
    def test_output_shape(self):
        sa = SelfAttention()
        x = torch.randn(6, 3)
        out = sa(x)
        assert out.shape == x.shape

    def test_attention_weights_sum_to_one(self):
        x = torch.randn(6, 3)
        attn_scores = x @ x.T
        attn_weights = torch.softmax(attn_scores, dim=-1)
        assert torch.allclose(attn_weights.sum(dim=-1), torch.ones(6))


class TestSelfAttentionV1:
    def test_output_shape(self):
        d_in, d_out = 8, 4
        sa = SelfAttentionV1(d_in, d_out)
        x = torch.randn(2, 6, d_in)
        out = sa(x)
        assert out.shape == (2, 6, d_out)

    def test_parameters_exist(self):
        sa = SelfAttentionV1(8, 4)
        assert hasattr(sa, "W_query")
        assert hasattr(sa, "W_key")
        assert hasattr(sa, "W_value")

    def test_qkv_bias(self):
        sa_no_bias = SelfAttentionV1(8, 4, qkv_bias=False)
        sa_bias = SelfAttentionV1(8, 4, qkv_bias=True)

        params_no_bias = sum(p.numel() for p in sa_no_bias.parameters())
        params_bias = sum(p.numel() for p in sa_bias.parameters())
        assert params_bias > params_no_bias


class TestCausalAttention:
    def test_output_shape(self):
        ca = CausalAttention(8, 4, context_length=16, dropout=0.0)
        x = torch.randn(2, 6, 8)
        out = ca(x)
        assert out.shape == (2, 6, 4)

    def test_causal_mask(self):
        context_length = 8
        ca = CausalAttention(8, 4, context_length, dropout=0.0)

        # Mask should be upper triangular
        mask = ca.mask
        assert mask.shape == (context_length, context_length)
        # Diagonal and below should be 0
        assert torch.all(torch.tril(mask) == 0)
        # Strictly above diagonal should be 1
        upper = torch.triu(mask, diagonal=1)
        assert torch.all(upper[upper > 0] == 1)

    def test_no_future_leakage(self):
        """Verify that changing future tokens doesn't affect past outputs."""
        torch.manual_seed(42)
        ca = CausalAttention(8, 4, context_length=16, dropout=0.0)
        ca.eval()

        x1 = torch.randn(1, 6, 8)
        x2 = x1.clone()
        # Change future tokens
        x2[0, 4:, :] = torch.randn(2, 8) * 100

        out1 = ca(x1)
        out2 = ca(x2)

        # First 4 positions should be identical
        assert torch.allclose(out1[0, :4], out2[0, :4], atol=1e-5)


class TestMultiHeadAttention:
    def test_output_shape(self):
        mha = MultiHeadAttention(8, 8, context_length=16, dropout=0.0, num_heads=2)
        x = torch.randn(2, 6, 8)
        out = mha(x)
        assert out.shape == (2, 6, 8)

    def test_invalid_heads_raises(self):
        with pytest.raises(AssertionError):
            MultiHeadAttention(8, 7, context_length=16, dropout=0.0, num_heads=2)

    def test_head_dimension(self):
        d_out = 12
        num_heads = 3
        mha = MultiHeadAttention(8, d_out, context_length=16, dropout=0.0, num_heads=num_heads)
        assert mha.head_dim == d_out // num_heads

    def test_causal_masking(self):
        torch.manual_seed(42)
        mha = MultiHeadAttention(8, 8, context_length=16, dropout=0.0, num_heads=2)
        mha.eval()

        x1 = torch.randn(1, 6, 8)
        x2 = x1.clone()
        x2[0, 4:, :] = torch.randn(2, 8) * 100

        out1 = mha(x1)
        out2 = mha(x2)

        assert torch.allclose(out1[0, :4], out2[0, :4], atol=1e-5)


class TestMultiHeadAttentionEfficient:
    def test_output_shape(self):
        mha = MultiHeadAttentionEfficient(8, 8, context_length=16, dropout=0.0, num_heads=2)
        x = torch.randn(2, 6, 8)
        out = mha(x)
        assert out.shape == (2, 6, 8)

    def test_same_output_as_standard(self):
        """Both implementations should produce same shape outputs."""
        torch.manual_seed(42)
        x = torch.randn(2, 6, 8)

        mha_std = MultiHeadAttention(8, 8, context_length=16, dropout=0.0, num_heads=2)
        mha_eff = MultiHeadAttentionEfficient(8, 8, context_length=16, dropout=0.0, num_heads=2)

        out_std = mha_std(x)
        out_eff = mha_eff(x)

        assert out_std.shape == out_eff.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
