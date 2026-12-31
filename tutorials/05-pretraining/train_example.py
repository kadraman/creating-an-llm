"""
Chapter 5 Example: Pretraining on Unlabeled Data

Run this script to pretrain a small GPT model.
Usage: python train_example.py

Note: This will take some time depending on your hardware.
Use --quick flag for a fast demo with fewer epochs.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import argparse
import torch
import tiktoken
from code.model import GPTModel, GPT_CONFIG_SMALL
from code.tokenizer import create_dataloader_v1
from code.training import (
    train_model_simple, train_model, plot_losses,
    text_to_token_ids, token_ids_to_text
)
from code.generation import generate_text_temperature
from code.utils import get_device, set_seed, format_number


def main():
    parser = argparse.ArgumentParser(description="Pretrain a small GPT model")
    parser.add_argument("--quick", action="store_true", help="Quick demo with fewer epochs")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=4e-4, help="Learning rate")
    args = parser.parse_args()

    set_seed(123)
    device = get_device()

    print("=" * 60)
    print("Chapter 5: Pretraining Example")
    print("=" * 60)

    # --- Load Data ---
    data_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample_texts", "training_corpus.txt"
    )
    with open(data_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # For quick demo, use a subset of the data
    if args.quick:
        raw_text = raw_text[:20000]

    print(f"\nDataset: {len(raw_text):,} characters")

    # --- Train/Val Split ---
    train_ratio = 0.90
    split_idx = int(train_ratio * len(raw_text))
    train_data = raw_text[:split_idx]
    val_data = raw_text[split_idx:]

    print(f"Train: {len(train_data):,} chars | Val: {len(val_data):,} chars")

    # --- Create Data Loaders ---
    batch_size = args.batch_size
    # Use smaller context for demo, full context for real training
    max_length = 32 if args.quick else GPT_CONFIG_SMALL["context_length"]

    train_loader = create_dataloader_v1(
        train_data, batch_size=batch_size, max_length=max_length,
        stride=max_length, shuffle=True, drop_last=True
    )
    val_loader = create_dataloader_v1(
        val_data, batch_size=batch_size, max_length=max_length,
        stride=max_length, shuffle=False, drop_last=False
    )

    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    if len(train_loader) == 0:
        print("ERROR: No training batches! Dataset too small for context length.")
        print("Try using --quick flag or providing more training data.")
        return

    # --- Create Model ---
    # Adjust config for quick demo
    config = GPT_CONFIG_SMALL.copy()
    if args.quick:
        config["context_length"] = max_length
        config["emb_dim"] = 64
        config["n_heads"] = 2
        config["n_layers"] = 2

    model = GPTModel(config)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {format_number(total_params)}")
    print(f"Device: {device}")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.1
    )

    # --- Training ---
    tokenizer = tiktoken.get_encoding("gpt2")
    num_epochs = 2 if args.quick else args.epochs

    print(f"\nStarting training for {num_epochs} epochs...")
    print("-" * 60)

    if args.quick:
        train_losses, val_losses, tokens_seen = train_model_simple(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            num_epochs=num_epochs,
            eval_freq=10,
            eval_iter=2,
            start_context="Every effort moves you",
            tokenizer=tokenizer,
        )
    else:
        train_losses, val_losses, tokens_seen, lrs = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            num_epochs=num_epochs,
            eval_freq=10,
            eval_iter=2,
            start_context="Every effort moves you",
            tokenizer=tokenizer,
            warmup_steps=20,
            initial_lr=args.lr,
            min_lr=args.lr * 0.1,
        )

    # --- Plot Losses ---
    print("\n" + "-" * 60)
    if train_losses:
        print("Training complete! Final results:")
        print(f"  Final train loss: {train_losses[-1]:.4f}")
        print(f"  Final val loss:   {val_losses[-1]:.4f}")
        print(f"  Tokens seen:      {format_number(tokens_seen[-1])}")

        # Save plot
        plot_path = os.path.join(os.path.dirname(__file__), "training_losses.png")
        try:
            plot_losses(train_losses, val_losses, tokens_seen, save_path=plot_path)
        except Exception as e:
            print(f"  (Could not save plot: {e})")
    else:
        print("No evaluation steps were recorded. Try more epochs or lower eval_freq.")

    # --- Text Generation Demo ---
    print("\n" + "-" * 60)
    print("Text Generation Demo:")
    print("-" * 60)

    model.eval()
    prompts = [
        "Every effort moves you",
        "The cat sat on",
        "In the middle of",
    ]

    for prompt in prompts:
        encoded = text_to_token_ids(prompt, tokenizer).to(device)

        print(f"\n  Prompt: '{prompt}'")

        for temp, top_k, label in [
            (0.0, None, "Greedy"),
            (0.7, 25, "Temp=0.7, top_k=25"),
            (1.2, 50, "Temp=1.2, top_k=50"),
        ]:
            out = generate_text_temperature(
                model, encoded, max_new_tokens=25,
                context_size=config["context_length"],
                temperature=temp, top_k=top_k
            )
            decoded = token_ids_to_text(out, tokenizer)
            # Clean up output
            decoded = decoded.replace("\n", " ")
            print(f"    [{label}]: {decoded[len(prompt):]}")

    # --- Save Model ---
    save_path = os.path.join(os.path.dirname(__file__), "pretrained_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }, save_path)
    print(f"\n  Model saved to: {save_path}")

    print("\n" + "=" * 60)
    print("Chapter 5 pretraining example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
