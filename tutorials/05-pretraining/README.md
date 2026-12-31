# Chapter 5: Pretraining on Unlabeled Data

## What You'll Learn

- How to set up a complete training loop
- Cross-entropy loss for language modeling
- Training and validation splits
- The AdamW optimizer
- Learning rate scheduling
- Gradient clipping
- Text generation during and after training
- Loading pretrained GPT-2 weights

## The Pretraining Objective

Pretraining teaches the model to predict the next token given previous tokens:

```
Input:  "The cat sat on the"
Target: "cat sat on the mat"
```

The model learns statistical patterns in language by minimizing the difference between its predictions and the actual next tokens.

## Loss Function: Cross-Entropy

For language modeling, we use **cross-entropy loss**:

```python
import torch.nn.functional as F

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)  # (batch, seq_len, vocab_size)
    
    # Flatten for cross-entropy computation
    loss = F.cross_entropy(
        logits.flatten(0, 1),      # (batch * seq_len, vocab_size)
        target_batch.flatten()      # (batch * seq_len)
    )
    return loss
```

**Why cross-entropy?**
- Measures the difference between predicted probability distribution and actual distribution
- Penalizes confident wrong predictions heavily
- Standard loss for classification tasks (next-token prediction is vocabulary-sized classification)

### Perplexity

**Perplexity** is a common evaluation metric: `perplexity = exp(loss)`

| Loss | Perplexity | Interpretation |
|------|-----------|----------------|
| 10.8 | ~50,000 | Random guessing (vocab_size=50257) |
| 5.0 | ~148 | Poor |
| 3.0 | ~20 | Moderate |
| 2.0 | ~7 | Good |
| 1.0 | ~2.7 | Very good |

## Training Loop

### Basic Training Loop

```python
def train_model_simple(model, train_loader, val_loader, optimizer, device,
                       num_epochs, eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            # 1. Reset gradients
            optimizer.zero_grad()
            
            # 2. Forward pass
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            
            # 3. Backward pass
            loss.backward()
            
            # 4. Update weights
            optimizer.step()
            
            tokens_seen += input_batch.numel()
            global_step += 1

            # 5. Periodic evaluation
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
```

### Evaluation Function

```python
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss
```

## Complete Pretraining Example

```python
import torch
import tiktoken
from code.model import GPTModel, GPT_CONFIG_SMALL
from code.tokenizer import create_dataloader_v1
from code.training import train_model_simple, plot_losses

# 1. Load data
with open("data/sample_texts/the_verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# 2. Split into train/validation
train_ratio = 0.90
split_idx = int(train_ratio * len(raw_text))
train_data = raw_text[:split_idx]
val_data = raw_text[split_idx:]

# 3. Create data loaders
train_loader = create_dataloader_v1(
    train_data, batch_size=2, max_length=128, stride=64,
    shuffle=True, drop_last=True
)
val_loader = create_dataloader_v1(
    val_data, batch_size=2, max_length=128, stride=64,
    shuffle=False, drop_last=False
)

# 4. Create model
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_SMALL)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 5. Create optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0004,
    weight_decay=0.1
)

# 6. Train
tokenizer = tiktoken.get_encoding("gpt2")
train_losses, val_losses, tokens_seen = train_model_simple(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    device=device,
    num_epochs=10,
    eval_freq=5,
    eval_iter=1,
    start_context="Every effort moves you",
    tokenizer=tokenizer
)

# 7. Plot results
plot_losses(train_losses, val_losses, tokens_seen)
```

## Advanced Training Techniques

### Learning Rate Scheduling

```python
import math

def create_lr_scheduler(optimizer, warmup_steps, total_steps, initial_lr, min_lr):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine decay
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(
            min_lr / initial_lr,
            0.5 * (1.0 + math.cos(math.pi * progress))
        )
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
```

**Why warmup + decay?**
- **Warmup**: Prevents early training instability from large gradients
- **Cosine decay**: Gradually reduces LR for fine-grained convergence

### Gradient Clipping

```python
# Clip gradients to prevent exploding gradients
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Advanced Training Loop

```python
def train_model_advanced(model, train_loader, val_loader, optimizer, device,
                         num_epochs, eval_freq, eval_iter, start_context, tokenizer,
                         warmup_steps=100, initial_lr=3e-5, min_lr=1e-6,
                         max_grad_norm=1.0):
    
    total_steps = len(train_loader) * num_epochs
    scheduler = create_lr_scheduler(
        optimizer, warmup_steps, total_steps, initial_lr, min_lr
    )
    
    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen = 0
    global_step = -1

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
                      f"Train {train_loss:.3f}, Val {val_loss:.3f}, "
                      f"LR {scheduler.get_last_lr()[0]:.2e}")

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen, track_lrs
```

## Text Generation Strategies

### 1. Greedy Decoding

Always pick the highest probability token. Fast but repetitive.

```python
output = generate_text_simple(model, idx, max_new_tokens=50, context_size=128)
```

### 2. Temperature Scaling

Control randomness by scaling logits before softmax:

```python
# Low temperature (focused)
output = generate_text_temperature(model, idx, 50, 128, temperature=0.5)

# High temperature (creative)
output = generate_text_temperature(model, idx, 50, 128, temperature=1.5)
```

### 3. Top-k Sampling

Only sample from the k most likely tokens:

```python
output = generate_text_temperature(model, idx, 50, 128, temperature=0.8, top_k=25)
```

### 4. Top-p (Nucleus) Sampling

Sample from the smallest set of tokens whose cumulative probability exceeds p:

```python
output = generate_text_top_p(model, idx, 50, 128, temperature=0.8, top_p=0.9)
```

## Loading Pretrained GPT-2 Weights

Instead of training from scratch, you can load OpenAI's pretrained GPT-2 weights:

```python
# Note: This requires the original GPT-2 checkpoint files
# See the reference repository for the complete download script

# Pseudo-code for loading pretrained weights:
# 1. Download GPT-2 checkpoint from OpenAI
# 2. Parse TensorFlow checkpoint
# 3. Map weights to our PyTorch model
# 4. Load state dict

# Example weight mapping:
# TF: "model/wte"           → PyTorch: model.tok_emb.weight
# TF: "model/wpe"           → PyTorch: model.pos_emb.weight
# TF: "model/h{N}/attn/c_attn/w" → PyTorch: model.trf_blocks[N].att.W_query/K/V.weight
# TF: "model/h{N}/attn/c_proj/w" → PyTorch: model.trf_blocks[N].att.out_proj.weight
# TF: "model/h{N}/mlp/c_fc/w"    → PyTorch: model.trf_blocks[N].ff.layers[0].weight
# TF: "model/h{N}/mlp/c_proj/w"  → PyTorch: model.trf_blocks[N].ff.layers[2].weight
```

## Exercises

### Exercise 5.1: Training from Scratch

Train the small GPT model on the sample text dataset. Experiment with:
- Different batch sizes (2, 4, 8)
- Different learning rates (1e-4, 4e-4, 1e-3)
- Different context lengths (64, 128, 256)

Plot the training and validation losses for each configuration.

### Exercise 5.2: Learning Rate Finder

Implement a learning rate finder that:
1. Starts with a very small LR
2. Exponentially increases LR each batch
3. Records the loss
4. Plots loss vs LR

Identify the optimal LR range where loss decreases fastest.

### Exercise 5.3: Overfitting a Single Batch

Train the model on a single batch of data (overfit test). The model should be able to memorize the batch and achieve near-zero loss. This verifies the training loop is correct.

### Exercise 5.4: Generation Quality Analysis

After training, generate text using different strategies and compare:
1. Greedy decoding
2. Temperature=0.7, top_k=40
3. Temperature=1.0, top_p=0.9
4. Temperature=1.3, top_k=50

Rate the outputs for coherence, creativity, and repetition.

### Exercise 5.5: Checkpoint and Resume

Implement checkpoint saving during training. Train for 5 epochs, save a checkpoint, then resume training for 5 more epochs. Verify the final loss matches uninterrupted training.

## Summary

- **Pretraining** teaches next-token prediction on unlabeled text
- **Cross-entropy loss** measures prediction quality
- **AdamW** is the standard optimizer for transformers
- **Learning rate scheduling** (warmup + cosine decay) improves convergence
- **Gradient clipping** prevents training instability
- **Generation strategies** control the tradeoff between quality and diversity
- **Perplexity** = exp(loss) is a common evaluation metric

## Next Steps

Continue to [Chapter 6: Classification Finetuning](../06-classification-finetuning/README.md) to adapt your model for specific tasks!

---

**Reference**: Chapter 5 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka
