# Chapter 6: Finetuning for Text Classification

## What You'll Learn

- How to adapt a pretrained LLM for classification tasks
- Adding a classification head to the GPT model
- Preparing labeled datasets
- Finetuning strategies (full vs. partial)
- Evaluating classification performance

## From Language Modeling to Classification

In pretraining, the model learns to predict the next token. For **classification**, we want the model to predict a **label** for an entire sequence:

```
Pretraining:  "The cat sat on the" → "mat"           (next token)
Classification: "This movie was great!" → "positive"  (sequence label)
```

## Classification Head Architecture

We replace the language modeling head (vocabulary projection) with a classification head:

```
┌─────────────────────────────────────────┐
│            GPT Model (frozen or         │
│            finetuned)                   │
│                                         │
│  Input: token IDs                       │
│     │                                   │
│     ▼                                   │
│  Embeddings + Transformer Blocks        │
│     │                                   │
│     ▼                                   │
│  Final LayerNorm                        │
│     │                                   │
│     ▼                                   │
│  ┌─────────────────────────────────┐    │
│  │  Classification Head (NEW)      │    │
│  │                                 │    │
│  │  Option A: Last token           │    │
│  │  h_last = output[:, -1, :]      │    │
│  │                                 │    │
│  │  Option B: Mean pooling         │    │
│  │  h_pooled = output.mean(dim=1)  │    │
│  │                                 │    │
│  │  Option C: First token (CLS)    │    │
│  │  h_cls = output[:, 0, :]        │    │
│  └─────────────────────────────────┘    │
│     │                                   │
│     ▼                                   │
│  Linear(emb_dim → num_classes)          │
│     │                                   │
│     ▼                                   │
│  Logits: (batch_size, num_classes)      │
└─────────────────────────────────────────┘
```

## Implementation

### Step 1: Modify the GPT Model

```python
import torch
import torch.nn as nn
from code.model import GPTModel

class GPTForClassification(nn.Module):
    def __init__(self, base_model, num_classes, pool_strategy="last"):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.pool_strategy = pool_strategy

        # Get embedding dimension from base model
        emb_dim = base_model.tok_emb.weight.shape[1]

        # Classification head
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, input_ids):
        # Get hidden states from base model (before output head)
        batch_size, seq_len = input_ids.shape

        tok_embeds = self.base_model.tok_emb(input_ids)
        pos_embeds = self.base_model.pos_emb(
            torch.arange(seq_len, device=input_ids.device)
        )
        x = tok_embeds + pos_embeds
        x = self.base_model.drop_emb(x)
        x = self.base_model.trf_blocks(x)
        x = self.base_model.final_norm(x)
        # x shape: (batch_size, seq_len, emb_dim)

        # Pool sequence into single vector
        if self.pool_strategy == "last":
            # Use last token (causal LM style)
            pooled = x[:, -1, :]
        elif self.pool_strategy == "mean":
            # Mean pooling across sequence
            pooled = x.mean(dim=1)
        elif self.pool_strategy == "first":
            # Use first token (BERT style)
            pooled = x[:, 0, :]
        else:
            raise ValueError(f"Unknown pool strategy: {self.pool_strategy}")

        # Classification logits
        logits = self.classifier(pooled)  # (batch_size, num_classes)
        return logits
```

### Step 2: Prepare a Classification Dataset

```python
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

class ClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encoded_texts = []

        # Pre-encode all texts
        for text in texts:
            encoded = tokenizer.encode(text)
            # Truncate if too long
            encoded = encoded[:max_length]
            # Pad if too short
            encoded += [0] * (max_length - len(encoded))
            self.encoded_texts.append(torch.tensor(encoded))

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.encoded_texts[idx], self.labels[idx]


def create_classification_dataloader(texts, labels, batch_size=8, 
                                      max_length=128, shuffle=True):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = ClassificationDataset(texts, labels, tokenizer, max_length)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle
    )
    return dataloader
```

### Step 3: Training Loop for Classification

```python
def train_classifier(model, train_loader, val_loader, optimizer, device,
                     num_epochs, eval_freq=50):
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_ids, labels in train_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits = model(input_ids)  # (batch_size, num_classes)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, train_acc = evaluate_classifier(
                    model, train_loader, device
                )
                val_loss, val_acc = evaluate_classifier(
                    model, val_loader, device
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                train_accs.append(train_acc)
                val_accs.append(val_acc)

                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, acc {train_acc:.2%} | "
                      f"Val loss {val_loss:.3f}, acc {val_acc:.2%}")

    return train_losses, val_losses, train_accs, val_accs


def evaluate_classifier(model, data_loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for input_ids, labels in data_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            logits = model(input_ids)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            total_loss += loss.item()

            predictions = torch.argmax(logits, dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    model.train()
    avg_loss = total_loss / len(data_loader)
    accuracy = correct / total
    return avg_loss, accuracy
```

### Step 4: Complete Finetuning Example

```python
import torch
import tiktoken
from code.model import GPTModel, GPT_CONFIG_SMALL

# Sample spam classification dataset
texts = [
    "You are a winner you have been specially selected",
    "Please unsubscribe from this list",
    "Hello, how are you doing today?",
    "Claim your free prize now!",
    "Thanks for your email, I'll get back to you soon",
    "URGENT: Your account has been compromised",
    "Meeting rescheduled to 3pm tomorrow",
    "Congratulations! You've won a million dollars",
] * 50  # Repeat for more training data

labels = [1, 1, 0, 1, 0, 1, 0, 1] * 50  # 1=spam, 0=ham

# Split into train/val
split_idx = int(0.8 * len(texts))
train_texts, val_texts = texts[:split_idx], texts[split_idx:]
train_labels, val_labels = labels[:split_idx], labels[split_idx:]

# Create data loaders
train_loader = create_classification_dataloader(
    train_texts, train_labels, batch_size=8, max_length=32
)
val_loader = create_classification_dataloader(
    val_texts, val_labels, batch_size=8, max_length=32, shuffle=False
)

# Create base model
base_model = GPTModel(GPT_CONFIG_SMALL)

# Wrap with classification head
num_classes = 2  # spam or ham
model = GPTForClassification(base_model, num_classes, pool_strategy="last")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)

# Train
train_classifier(model, train_loader, val_loader, optimizer, device, num_epochs=5)

# Inference
model.eval()
test_text = "Claim your free prize now!"
tokenizer = tiktoken.get_encoding("gpt2")
encoded = tokenizer.encode(test_text)[:32]
encoded += [0] * (32 - len(encoded))
input_tensor = torch.tensor(encoded).unsqueeze(0).to(device)

with torch.no_grad():
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=-1)
    prediction = torch.argmax(probs, dim=-1)

print(f"Text: {test_text}")
print(f"Probabilities: {probs}")
print(f"Prediction: {'Spam' if prediction.item() == 1 else 'Not spam'}")
```

## Finetuning Strategies

### 1. Full Finetuning

Update all model parameters:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
```

**Pros**: Maximum flexibility
**Cons**: Slow, requires more memory, risk of catastrophic forgetting

### 2. Last Layer Only (Linear Probing)

Freeze the base model, only train the classification head:

```python
# Freeze base model
for param in model.base_model.parameters():
    param.requires_grad = False

# Only train classifier
optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3)
```

**Pros**: Fast, less memory, prevents overfitting
**Cons**: Limited adaptation capacity

### 3. Gradual Unfreezing

Start with frozen base, gradually unfreeze layers:

```python
# Phase 1: Train only classifier (epochs 1-2)
for param in model.base_model.parameters():
    param.requires_grad = False

# Phase 2: Unfreeze last transformer block (epochs 3-4)
for param in model.base_model.trf_blocks[-1].parameters():
    param.requires_grad = True

# Phase 3: Unfreeze all (epochs 5+)
for param in model.base_model.parameters():
    param.requires_grad = True
```

### 4. Discriminative Learning Rates

Use different learning rates for different parts:

```python
optimizer = torch.optim.AdamW([
    {"params": model.base_model.tok_emb.parameters(), "lr": 1e-6},
    {"params": model.base_model.trf_blocks.parameters(), "lr": 1e-5},
    {"params": model.classifier.parameters(), "lr": 1e-3},
])
```

## Exercises

### Exercise 6.1: Pooling Strategy Comparison

Train classifiers using three pooling strategies:
1. Last token
2. Mean pooling
3. First token

Compare their accuracy on a sentiment classification task. Which works best and why?

### Exercise 6.2: Dataset Size Impact

Finetune on datasets of increasing size (100, 500, 1000, 5000 samples). Plot accuracy vs. dataset size. How many samples are needed for good performance?

### Exercise 6.3: Learning Rate Sweep

Try learning rates: 1e-6, 1e-5, 1e-4, 1e-3. For each:
- Record final accuracy
- Note training stability
- Identify the optimal range

### Exercise 6.4: Multi-Class Classification

Extend the binary classifier to handle 5 classes (e.g., 1-5 star review ratings). Modify the classification head and loss function accordingly.

### Exercise 6.5: Confusion Matrix

After training, generate a confusion matrix to visualize per-class performance. Identify which classes are most commonly confused.

### Exercise 6.6: Finetuning vs. Training from Scratch

Compare:
1. Finetuning a pretrained model
2. Training a classifier from random initialization

On a small dataset (500 samples), which performs better? How does the gap change with dataset size?

## Summary

- **Classification finetuning** adapts pretrained LLMs for label prediction
- **Classification head** replaces the language modeling head
- **Pooling strategies** (last, mean, first) aggregate sequence information
- **Full finetuning** updates all parameters; **linear probing** only trains the head
- **Gradual unfreezing** and **discriminative LRs** offer middle ground
- Cross-entropy loss and accuracy are standard metrics

## Next Steps

Continue to [Chapter 7: Instruction Finetuning](../07-instruction-finetuning/README.md) to teach your model to follow instructions!

---

**Reference**: Chapter 6 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka
