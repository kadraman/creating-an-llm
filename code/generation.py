"""
Text generation utilities for the LLM tutorial.

This module provides various text generation strategies:
- generate_text_simple: Greedy decoding
- generate_text_temperature: Temperature scaling + top-k sampling
- generate_text_beam_search: Beam search decoding (bonus)

Reference: Chapter 5 of "Build a Large Language Model (From Scratch)"
"""

import torch
import torch.nn.functional as F


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """Generate text using greedy decoding (argmax at each step).

    This is the simplest generation strategy but tends to produce
    repetitive text.
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def generate_text_temperature(model, idx, max_new_tokens, context_size,
                              temperature=1.0, top_k=None, eos_id=None):
    """Generate text with temperature scaling and optional top-k sampling.

    Args:
        model: GPTModel instance
        idx: Starting token indices (batch_size, seq_len)
        max_new_tokens: Number of tokens to generate
        context_size: Maximum context window
        temperature: Sampling temperature
            - temperature=1.0: no change (original distribution)
            - temperature<1.0: sharper distribution (more focused)
            - temperature>1.0: flatter distribution (more random)
            - temperature=0: greedy decoding
        top_k: If set, only sample from top k most likely tokens
        eos_id: Stop generation when this token is produced

    Returns:
        Extended token indices
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]

        # Top-k filtering
        if top_k is not None:
            top_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits
            )

        # Temperature scaling and sampling
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        # Check for end-of-sequence
        if eos_id is not None:
            if (idx_next == eos_id).any():
                break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def generate_text_top_p(model, idx, max_new_tokens, context_size,
                        temperature=1.0, top_p=0.9, eos_id=None):
    """Generate text using nucleus (top-p) sampling.

    Top-p sampling dynamically selects the smallest set of tokens
    whose cumulative probability exceeds threshold p.

    Args:
        top_p: Cumulative probability threshold (0.0 to 1.0)
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]

        if temperature > 0.0:
            logits = logits / temperature

        # Sort logits in descending order
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift right to keep first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # Scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)

        if eos_id is not None and (idx_next == eos_id).any():
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def generate_text_beam_search(model, idx, max_new_tokens, context_size,
                              beam_width=5, eos_id=None):
    """Generate text using beam search.

    Maintains multiple candidate sequences (beams) and selects
    the most probable overall sequence.

    Note: This is a simplified implementation for educational purposes.
    """
    batch_size = idx.shape[0]
    assert batch_size == 1, "Beam search implementation supports batch_size=1 only"

    # Each beam: (sequence, score)
    beams = [(idx, 0.0)]

    for _ in range(max_new_tokens):
        candidates = []

        for seq, score in beams:
            idx_cond = seq[:, -context_size:]

            with torch.no_grad():
                logits = model(idx_cond)

            logits = logits[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)

            # Get top-k candidates from this beam
            topk_log_probs, topk_indices = torch.topk(log_probs, beam_width, dim=-1)

            for i in range(beam_width):
                next_token = topk_indices[0, i].unsqueeze(0).unsqueeze(0)
                next_score = score + topk_log_probs[0, i].item()
                next_seq = torch.cat((seq, next_token), dim=1)
                candidates.append((next_seq, next_score))

        # Keep top beam_width candidates
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_width]

        # Check if all beams ended with EOS
        if eos_id is not None:
            if all((seq[0, -1].item() == eos_id) for seq, _ in beams):
                break

    # Return the best beam
    best_seq, _ = beams[0]
    return best_seq


def generate_with_prompt(model, tokenizer, prompt, max_new_tokens=50,
                         context_size=1024, temperature=1.0, top_k=None,
                         device="cpu"):
    """High-level text generation function.

    Args:
        model: GPTModel instance
        tokenizer: tiktoken tokenizer
        prompt: Starting text string
        max_new_tokens: Number of tokens to generate
        context_size: Model's context window size
        temperature: Sampling temperature
        top_k: Top-k filtering
        device: torch device

    Returns:
        Generated text string
    """
    model.eval()

    encoded = tokenizer.encode(prompt)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0).to(device)

    with torch.no_grad():
        token_ids = generate_text_temperature(
            model=model,
            idx=encoded_tensor,
            max_new_tokens=max_new_tokens,
            context_size=context_size,
            temperature=temperature,
            top_k=top_k,
        )

    decoded = tokenizer.decode(token_ids.squeeze(0).tolist())
    model.train()
    return decoded


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Text generation utilities module loaded successfully.")
    print("Available generation strategies:")
    print("  - generate_text_simple: Greedy decoding")
    print("  - generate_text_temperature: Temperature + top-k sampling")
    print("  - generate_text_top_p: Nucleus (top-p) sampling")
    print("  - generate_text_beam_search: Beam search")
    print("  - generate_with_prompt: High-level API")
