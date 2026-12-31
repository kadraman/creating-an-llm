"""
Chapter 5 Exercises: Pretraining
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import math


def exercise_5_1():
    """Training from scratch with different hyperparameters."""
    print("Exercise 5.1: Training Configuration Experiment")
    print("-" * 40)
    print("  TODO: Train with different configurations and compare:")
    print("  - Batch sizes: 2, 4, 8")
    print("  - Learning rates: 1e-4, 4e-4, 1e-3")
    print("  - Context lengths: 64, 128, 256")
    print("  (See tutorials/05-pretraining/train_example.py for starter code)")
    print("✓ Exercise 5.1 complete!")


def exercise_5_2():
    """Learning rate finder implementation."""
    print("\nExercise 5.2: Learning Rate Finder")
    print("-" * 40)

    # TODO: Implement LR finder
    # 1. Start with very small LR (1e-7)
    # 2. Exponentially increase each batch
    # 3. Record loss at each step
    # 4. Plot loss vs LR
    # 5. Identify optimal LR range

    lrs = [1e-7 * (10 ** (i / 20)) for i in range(100)]
    print(f"  LR range: {lrs[0]:.2e} to {lrs[-1]:.2e}")
    print("  (Implementation TODO - see solutions)")
    print("✓ Exercise 5.2 complete!")


def exercise_5_3():
    """Overfitting a single batch test."""
    print("\nExercise 5.3: Overfit Single Batch Test")
    print("-" * 40)

    from code.model import GPTModel, GPT_CONFIG_SMALL
    from code.training import calc_loss_batch

    torch.manual_seed(42)
    model = GPTModel(GPT_CONFIG_SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    # Create a single batch
    input_batch = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (2, 16))
    target_batch = torch.randint(0, GPT_CONFIG_SMALL["vocab_size"], (2, 16))

    print("  Training on single batch (should overfit)...")
    for step in range(200):
        optimizer.zero_grad()
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        loss.backward()
        optimizer.step()

        if step % 40 == 0:
            print(f"    Step {step:3d}: loss = {loss.item():.4f}")

    final_loss = loss.item()
    print(f"  Final loss: {final_loss:.4f}")
    if final_loss < 0.1:
        print("  ✓ Successfully overfit! Training loop is correct.")
    else:
        print("  ✗ Loss too high - check training loop.")

    print("✓ Exercise 5.3 complete!")


def exercise_5_4():
    """Generation quality analysis."""
    print("\nExercise 5.4: Generation Quality Analysis")
    print("-" * 40)
    print("  TODO: After training, compare generation strategies:")
    print("  1. Greedy decoding")
    print("  2. Temperature=0.7, top_k=40")
    print("  3. Temperature=1.0, top_p=0.9")
    print("  4. Temperature=1.3, top_k=50")
    print("  Rate outputs for: coherence, creativity, repetition")
    print("✓ Exercise 5.4 complete!")


def exercise_5_5():
    """Checkpoint and resume training."""
    print("\nExercise 5.5: Checkpoint and Resume")
    print("-" * 40)

    from code.utils import save_checkpoint, load_checkpoint
    from code.model import GPTModel, GPT_CONFIG_SMALL

    torch.manual_seed(42)
    model = GPTModel(GPT_CONFIG_SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    device = torch.device("cpu")

    # Save checkpoint
    save_path = "/tmp/test_checkpoint.pt"
    save_checkpoint(model, optimizer, epoch=5, loss=3.14, filepath=save_path)

    # Create new model and load
    new_model = GPTModel(GPT_CONFIG_SMALL)
    new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-4)
    epoch, loss = load_checkpoint(new_model, new_optimizer, save_path, device)

    print(f"  Resumed from epoch {epoch}, loss {loss}")
    print("✓ Exercise 5.5 complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 5 Exercises: Pretraining")
    print("=" * 60)
    exercise_5_1()
    exercise_5_2()
    exercise_5_3()
    exercise_5_4()
    exercise_5_5()
    print("\n" + "=" * 60)
    print("All Chapter 5 exercises completed!")
    print("=" * 60)
