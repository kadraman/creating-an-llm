"""
Training utilities for the LLM tutorial.

This module provides:
- text_to_token_ids: Convert text to token tensor
- token_ids_to_text: Convert token tensor to text
- calc_loss_batch: Calculate loss for a single batch
- calc_loss_loader: Calculate average loss over a data loader
- evaluate_model: Evaluate model on train and validation sets
- train_model_simple: Basic training loop
- train_model: Advanced training loop with LR scheduling and gradient clipping

Reference: Chapter 5 of "Build a Large Language Model (From Scratch)"
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import tiktoken
import math


def text_to_token_ids(text, tokenizer):
    """Convert text to token ID tensor with batch dimension."""
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    """Convert token ID tensor to text (removes batch dimension)."""
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    """Calculate cross-entropy loss for a single batch.

    Args:
        input_batch: Input token IDs (batch_size, seq_len)
        target_batch: Target token IDs (batch_size, seq_len)
        model: GPTModel instance
        device: torch device

    Returns:
        Scalar loss tensor
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)
    # Flatten for cross-entropy: (batch * seq, vocab) vs (batch * seq)
    loss = F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Calculate average loss over a data loader.

    Args:
        data_loader: PyTorch DataLoader
        model: GPTModel instance
        device: torch device
        num_batches: Limit number of batches (None = all)

    Returns:
        Average loss as float
    """
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """Evaluate model on training and validation sets.

    Returns:
        Tuple of (train_loss, val_loss)
    """
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context, max_new_tokens=50):
    """Generate and print a text sample during training."""
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    with torch.no_grad():
        from code.model import generate_text_simple
        token_ids = generate_text_simple(
            model=model,
            idx=encoded,
            max_new_tokens=max_new_tokens,
            context_size=context_size,
        )
        decoded_text = token_ids_to_text(token_ids, tokenizer)
        print(f"  Sample: {decoded_text.replace(chr(10), ' ')}")
    model.train()


def train_model_simple(model, train_loader, val_loader, optimizer, device,
                       num_epochs, eval_freq, eval_iter, start_context, tokenizer):
    """Basic training loop for GPT pretraining.

    Args:
        model: GPTModel instance
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        optimizer: PyTorch optimizer
        device: torch device
        num_epochs: Number of training epochs
        eval_freq: Evaluate every N steps
        eval_iter: Number of batches for evaluation
        start_context: Prompt for sample generation
        tokenizer: Tokenizer instance

    Returns:
        Tuple of (train_losses, val_losses, tokens_seen_list)
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Generate sample after each epoch
        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


def train_model(model, train_loader, val_loader, optimizer, device,
                num_epochs, eval_freq, eval_iter, start_context, tokenizer,
                warmup_steps=100, initial_lr=3e-5, min_lr=1e-6,
                weight_decay=0.1, max_grad_norm=1.0):
    """Advanced training loop with LR scheduling and gradient clipping.

    Features:
    - Linear warmup followed by cosine decay
    - Gradient clipping for training stability
    - Weight decay (AdamW)

    Args:
        model: GPTModel instance
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        optimizer: PyTorch optimizer (AdamW recommended)
        device: torch device
        num_epochs: Number of training epochs
        eval_freq: Evaluate every N steps
        eval_iter: Number of batches for evaluation
        start_context: Prompt for sample generation
        tokenizer: Tokenizer instance
        warmup_steps: Number of linear warmup steps
        initial_lr: Peak learning rate after warmup
        min_lr: Minimum learning rate
        weight_decay: L2 regularization coefficient
        max_grad_norm: Maximum gradient norm for clipping

    Returns:
        Tuple of (train_losses, val_losses, track_tokens_seen, lrs)
    """
    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen = 0
    global_step = -1

    # Total training steps for LR scheduling
    total_steps = len(train_loader) * num_epochs

    # LR scheduler: linear warmup + cosine decay
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr / initial_lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()
            scheduler.step()

            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                track_lrs.append(scheduler.get_last_lr()[0])
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}, "
                      f"LR {scheduler.get_last_lr()[0]:.2e}")

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen, track_lrs


def plot_losses(train_losses, val_losses, tokens_seen, save_path=None):
    """Plot training and validation losses."""
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(train_losses, label="Training loss", marker="o", markersize=3)
    ax1.plot(val_losses, label="Validation loss", marker="s", markersize=3)
    ax1.set_xlabel("Evaluation step")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.set_title("Training and Validation Loss")

    # Secondary x-axis for tokens seen
    ax2 = ax1.twiny()
    ax2.set_xlabel("Tokens seen")
    ax2.set_xticks(ax1.get_xticks())
    ax2.set_xticklabels([f"{t/1000:.0f}k" for t in tokens_seen])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Training utilities module loaded successfully.")
    print("Use train_model_simple() or train_model() for training.")
    print("See tutorials/05-pretraining/ for a complete example.")
