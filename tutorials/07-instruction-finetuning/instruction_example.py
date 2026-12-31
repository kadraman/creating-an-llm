"""
Chapter 7 Example: Instruction Finetuning

Run this script to finetune a GPT model to follow instructions.
Usage: python instruction_example.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import torch.nn as nn
import tiktoken
from torch.utils.data import Dataset, DataLoader
from functools import partial
from code.model import GPTModel, GPT_CONFIG_SMALL
from code.generation import generate_text_temperature
from code.utils import get_device, set_seed


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            full_text = format_input(entry) + f"\n\n### Response:\n{entry['output']}"
            encoded = tokenizer.encode(full_text)
            self.encoded_texts.append(encoded)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.encoded_texts[idx]


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100,
                      allowed_max_length=None, device="cpu"):
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


def generate_response(model, tokenizer, instruction, input_text="",
                      max_new_tokens=50, device="cpu"):
    entry = {"instruction": instruction, "input": input_text, "output": ""}
    prompt = format_input(entry) + "\n\n### Response:\n"

    encoded = tokenizer.encode(prompt)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        output = generate_text_temperature(
            model, encoded_tensor, max_new_tokens=max_new_tokens,
            context_size=GPT_CONFIG_SMALL["context_length"],
            temperature=0.7, top_k=40
        )

    decoded = tokenizer.decode(output.squeeze(0).tolist())
    response = decoded.split("### Response:")[-1].strip()
    model.train()
    return response


def main():
    set_seed(123)
    device = get_device()

    print("=" * 60)
    print("Chapter 7: Instruction Finetuning Example")
    print("=" * 60)

    # Instruction dataset
    instruction_data = [
        {"instruction": "Translate to French.", "input": "Hello, how are you?",
         "output": "Bonjour, comment allez-vous?"},
        {"instruction": "What is 2 + 2?", "input": "",
         "output": "2 + 2 equals 4."},
        {"instruction": "Name three primary colors.", "input": "",
         "output": "The three primary colors are red, blue, and yellow."},
        {"instruction": "Reverse this string.", "input": "hello",
         "output": "olleh"},
        {"instruction": "Translate to Spanish.", "input": "Good morning",
         "output": "Buenos dias"},
        {"instruction": "What is the capital of France?", "input": "",
         "output": "The capital of France is Paris."},
        {"instruction": "Count from 1 to 5.", "input": "",
         "output": "1, 2, 3, 4, 5"},
        {"instruction": "Translate to German.", "input": "Thank you",
         "output": "Danke schoen"},
        {"instruction": "What color is the sky?", "input": "",
         "output": "The sky is typically blue during a clear day."},
        {"instruction": "Spell the word 'cat' backwards.", "input": "",
         "output": "tac"},
    ] * 15

    split_idx = int(0.85 * len(instruction_data))
    train_data = instruction_data[:split_idx]
    val_data = instruction_data[split_idx:]

    print(f"\nDataset: {len(instruction_data)} instruction pairs")
    print(f"Train: {len(train_data)} | Val: {len(val_data)}")

    tokenizer = tiktoken.get_encoding("gpt2")

    train_ds = InstructionDataset(train_data, tokenizer)
    val_ds = InstructionDataset(val_data, tokenizer)

    collate_fn = partial(custom_collate_fn, device="cpu", allowed_max_length=256)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_fn)

    # Create model
    print("\nCreating model...")
    model = GPTModel(GPT_CONFIG_SMALL)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.1)

    # Training
    print("\nFinetuning...")
    print("-" * 60)

    num_epochs = 3
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = nn.functional.cross_entropy(
                logits.flatten(0, 1), targets.flatten(), ignore_index=-100
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        print(f"  Epoch {epoch+1}/{num_epochs}: loss={avg_loss:.4f}")

        # Sample generation
        sample = generate_response(
            model, tokenizer,
            instruction="What is 2 + 2?",
            device=device
        )
        print(f"    Sample: 'What is 2 + 2?' -> '{sample[:80]}'")

    # Inference demo
    print("\n" + "=" * 60)
    print("Instruction Following Demo:")
    print("=" * 60)

    test_instructions = [
        ("Translate to French.", "Goodbye"),
        ("What is 3 + 3?", ""),
        ("Name a fruit.", ""),
        ("Reverse this string.", "world"),
    ]

    for instruction, input_text in test_instructions:
        response = generate_response(
            model, tokenizer, instruction, input_text, device=device
        )
        print(f"\n  Instruction: {instruction}")
        if input_text:
            print(f"  Input: {input_text}")
        print(f"  Response: {response[:100]}")

    print("\n" + "=" * 60)
    print("Chapter 7 example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
