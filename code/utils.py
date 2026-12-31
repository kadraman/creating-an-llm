"""
Utility functions for the LLM tutorial.

This module provides helper functions for:
- Device detection (CUDA, MPS, CPU)
- Checkpoint saving/loading
- Text data loading
- Model inspection
"""

import torch
import os


def get_device():
    """Automatically detect the best available device.

    Returns:
        torch.device: CUDA > MPS > CPU
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon MPS device")
    else:
        device = torch.device("cpu")
        print("Using CPU device")
    return device


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save model and optimizer state to a checkpoint file.

    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        epoch: Current epoch number
        loss: Current loss value
        filepath: Path to save checkpoint
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath, device):
    """Load model and optimizer state from a checkpoint file.

    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        filepath: Path to checkpoint file
        device: torch device

    Returns:
        Tuple of (epoch, loss)
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    print(f"Checkpoint loaded from {filepath} (epoch {epoch}, loss {loss:.4f})")
    return epoch, loss


def load_text_file(filepath):
    """Load text from a file.

    Args:
        filepath: Path to text file

    Returns:
        Text content as string
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def print_model_summary(model, name="Model"):
    """Print a summary of model architecture and parameter count."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 60)
    print(f"{name} Summary")
    print("=" * 60)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print("-" * 60)

    # Print module breakdown
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {params:,} parameters")
    print("=" * 60)


def set_seed(seed=123):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters_by_component(model):
    """Count parameters broken down by model component."""
    components = {}
    for name, module in model.named_children():
        count = sum(p.numel() for p in module.parameters())
        components[name] = count
    return components


def format_number(num):
    """Format large numbers with K/M/B suffixes."""
    if num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif num >= 1e3:
        return f"{num/1e3:.2f}K"
    return str(num)


if __name__ == "__main__":
    print("Utility functions module loaded successfully.")
    device = get_device()
    print(f"Detected device: {device}")
