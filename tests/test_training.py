"""
Unit tests for the training module.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import tiktoken
from code.model import GPTModel, GPT_CONFIG_SMALL
from code.tokenizer import create_dataloader_v1
from code.training import (
    text_to_token_ids, token_ids_to_text,
    calc_loss_batch, calc_loss_loader, evaluate_model
)


SAMPLE_TEXT = "Hello world. This is a test. " * 50


@pytest.fixture
def small_model():
    torch.manual_seed(42)
    return GPTModel(GPT_CONFIG_SMALL)


@pytest.fixture
def tokenizer():
    return tiktoken.get_encoding("gpt2")


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def small_dataloader():
    return create_dataloader_v1(
        SAMPLE_TEXT, batch_size=2, max_length=16, stride=8, shuffle=False
    )


class TestTextConversion:
    def test_text_to_token_ids(self, tokenizer):
        text = "Hello world"
        ids = text_to_token_ids(text, tokenizer)
        assert ids.shape == (1, len(tokenizer.encode(text)))

    def test_token_ids_to_text(self, tokenizer):
        text = "Hello world"
        ids = text_to_token_ids(text, tokenizer)
        decoded = token_ids_to_text(ids, tokenizer)
        assert decoded == text

    def test_roundtrip(self, tokenizer):
        text = "The quick brown fox jumps over the lazy dog."
        ids = text_to_token_ids(text, tokenizer)
        decoded = token_ids_to_text(ids, tokenizer)
        assert decoded == text


class TestLossCalculation:
    def test_calc_loss_batch(self, small_model, device, small_dataloader):
        for input_batch, target_batch in small_dataloader:
            loss = calc_loss_batch(input_batch, target_batch, small_model, device)
            assert loss.item() > 0
            assert isinstance(loss.item(), float)
            break

    def test_loss_decreases_with_training(self, small_model, device, small_dataloader):
        optimizer = torch.optim.AdamW(small_model.parameters(), lr=1e-3)

        losses = []
        for i, (input_batch, target_batch) in enumerate(small_dataloader):
            if i >= 5:
                break
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, small_model, device)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should generally decrease (or at least not increase significantly)
        assert losses[-1] < losses[0] * 1.5

    def test_calc_loss_loader(self, small_model, device, small_dataloader):
        avg_loss = calc_loss_loader(small_dataloader, small_model, device)
        assert avg_loss > 0
        assert isinstance(avg_loss, float)

    def test_calc_loss_loader_with_limit(self, small_model, device, small_dataloader):
        avg_loss = calc_loss_loader(small_dataloader, small_model, device, num_batches=2)
        assert avg_loss > 0


class TestEvaluation:
    def test_evaluate_model(self, small_model, device, small_dataloader):
        train_loss, val_loss = evaluate_model(
            small_model, small_dataloader, small_dataloader, device, eval_iter=2
        )
        assert train_loss > 0
        assert val_loss > 0
        assert isinstance(train_loss, float)
        assert isinstance(val_loss, float)

    def test_eval_mode_restored(self, small_model, device, small_dataloader):
        small_model.train()
        _ = evaluate_model(small_model, small_dataloader, small_dataloader, device, eval_iter=1)
        assert small_model.training  # Should be back in train mode


class TestPerplexity:
    def test_perplexity_calculation(self, small_model, device, small_dataloader):
        import math
        avg_loss = calc_loss_loader(small_dataloader, small_model, device, num_batches=2)
        perplexity = math.exp(avg_loss)
        assert perplexity > 1
        # Untrained model should have high perplexity
        assert perplexity > 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
