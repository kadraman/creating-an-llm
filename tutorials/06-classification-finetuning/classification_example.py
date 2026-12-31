"""
Chapter 6 Example: Classification Finetuning

Run this script to finetune a GPT model for text classification.
Usage: python classification_example.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import torch.nn as nn
import tiktoken
from torch.utils.data import Dataset, DataLoader
from code.model import GPTModel, GPT_CONFIG_SMALL
from code.utils import get_device, set_seed


class GPTForClassification(nn.Module):
    def __init__(self, base_model, num_classes, pool_strategy="last"):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.pool_strategy = pool_strategy
        emb_dim = base_model.tok_emb.weight.shape[1]
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        tok_embeds = self.base_model.tok_emb(input_ids)
        pos_embeds = self.base_model.pos_emb(
            torch.arange(seq_len, device=input_ids.device)
        )
        x = tok_embeds + pos_embeds
        x = self.base_model.drop_emb(x)
        x = self.base_model.trf_blocks(x)
        x = self.base_model.final_norm(x)

        if self.pool_strategy == "last":
            pooled = x[:, -1, :]
        elif self.pool_strategy == "mean":
            pooled = x.mean(dim=1)
        elif self.pool_strategy == "first":
            pooled = x[:, 0, :]
        else:
            raise ValueError(f"Unknown pool strategy: {self.pool_strategy}")

        logits = self.classifier(pooled)
        return logits


class ClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.labels = labels
        self.encoded_texts = []
        for text in texts:
            encoded = tokenizer.encode(text)[:max_length]
            encoded += [0] * (max_length - len(encoded))
            self.encoded_texts.append(torch.tensor(encoded))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.encoded_texts[idx], self.labels[idx]


def evaluate(model, data_loader, device):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, labels)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    model.train()
    return total_loss / len(data_loader), correct / total


def main():
    set_seed(123)
    device = get_device()

    print("=" * 60)
    print("Chapter 6: Classification Finetuning Example")
    print("=" * 60)

    # Spam dataset
    spam_texts = [
        "You are a winner you have been specially selected",
        "Claim your free prize now!",
        "URGENT: Your account has been compromised",
        "Congratulations! You've won a million dollars",
        "Click here to claim your reward",
        "You have been selected for a special offer",
        "Act now! Limited time offer inside",
        "Free money waiting for you claim now",
    ]
    ham_texts = [
        "Hello, how are you doing today?",
        "Thanks for your email I'll get back to you soon",
        "Meeting rescheduled to 3pm tomorrow",
        "Please review the attached document",
        "Let me know if you have any questions",
        "Hope you are having a great day",
        "The project deadline has been extended",
        "Can we schedule a call for next week",
    ]

    texts = (spam_texts + ham_texts) * 30
    labels = ([1] * len(spam_texts) + [0] * len(ham_texts)) * 30

    # Shuffle
    import random
    random.seed(42)
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)

    split_idx = int(0.8 * len(texts))
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]

    print(f"\nDataset: {len(texts)} samples ({sum(labels)} spam, {len(labels)-sum(labels)} ham)")
    print(f"Train: {len(train_texts)} | Val: {len(val_texts)}")

    tokenizer = tiktoken.get_encoding("gpt2")
    max_length = 32

    train_ds = ClassificationDataset(train_texts, train_labels, tokenizer, max_length)
    val_ds = ClassificationDataset(val_texts, val_labels, tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    # Create model
    print("\nCreating model...")
    base_model = GPTModel(GPT_CONFIG_SMALL)

    for pool_strategy in ["last", "mean", "first"]:
        print(f"\n{'='*40}")
        print(f"Pool strategy: {pool_strategy}")
        print(f"{'='*40}")

        model = GPTForClassification(base_model, num_classes=2, pool_strategy=pool_strategy)
        model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)

        num_epochs = 5
        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0
            for inputs, labels_batch in train_loader:
                inputs, labels_batch = inputs.to(device), labels_batch.to(device)
                optimizer.zero_grad()
                logits = model(inputs)
                loss = nn.functional.cross_entropy(logits, labels_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            train_loss, train_acc = evaluate(model, train_loader, device)
            val_loss, val_acc = evaluate(model, val_loader, device)
            print(f"  Epoch {epoch+1}/{num_epochs}: "
                  f"train_loss={train_loss:.4f}, train_acc={train_acc:.2%} | "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.2%}")

    # Final inference demo
    print("\n" + "=" * 60)
    print("Inference Demo (using 'last' pool strategy):")
    print("=" * 60)

    model = GPTForClassification(base_model, num_classes=2, pool_strategy="last")
    model.to(device)
    model.eval()

    test_texts = [
        "Claim your free prize now!",
        "Hello, can we meet tomorrow?",
        "URGENT: You won money click here",
        "Thanks for the update on the project",
    ]

    for text in test_texts:
        encoded = tokenizer.encode(text)[:max_length]
        encoded += [0] * (max_length - len(encoded))
        input_tensor = torch.tensor(encoded).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()

        label = "SPAM" if pred == 1 else "HAM"
        confidence = probs[0, pred].item()
        print(f"  '{text}'")
        print(f"    -> {label} (confidence: {confidence:.2%})")

    print("\n" + "=" * 60)
    print("Chapter 6 example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
