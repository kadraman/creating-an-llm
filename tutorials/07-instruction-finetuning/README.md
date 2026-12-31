# Chapter 7: Finetuning to Follow Instructions

## What You'll Learn

- How to format instruction-response datasets
- Building an instruction finetuning pipeline
- Teaching the model to follow commands
- Evaluating instruction-following capability
- Creating a simple chatbot interface

## From Pretraining to Instruction Following

**Pretrained models** are good at completing text but not at following instructions:

```
Pretrained model:
Input:  "Translate 'hello' to French:"
Output: "Translate 'hello' to French: Translate 'hello' to..." (just continues)

Instruction-tuned model:
Input:  "Translate 'hello' to French:"
Output: "Bonjour!" (actually follows the instruction)
```

**Instruction finetuning** teaches the model to respond appropriately to commands and questions.

## Instruction Dataset Format

Instruction datasets typically follow this format:

```json
[
  {
    "instruction": "Translate the following sentence to French.",
    "input": "Hello, how are you?",
    "output": "Bonjour, comment allez-vous?"
  },
  {
    "instruction": "Summarize this article in one sentence.",
    "input": "The quick brown fox jumps over the lazy dog. This pangram contains all letters.",
    "output": "A pangram sentence containing every letter of the alphabet."
  },
  {
    "instruction": "What is the capital of France?",
    "input": "",
    "output": "The capital of France is Paris."
  }
]
```

### Prompt Formatting

We need to format instructions into a consistent prompt template:

```python
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    return instruction_text + input_text

# Example
entry = {
    "instruction": "Translate to French.",
    "input": "Hello, world!",
    "output": "Bonjour, le monde!"
}

prompt = format_input(entry)
print(prompt)
```

Output:
```
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Translate to French.

### Input:
Hello, world!

### Response:
Bonjour, le monde!
```

## Building the Instruction Dataset

```python
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer
        self.encoded_texts = []

        for entry in data:
            # Format the full conversation
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text

            # Encode
            encoded = tokenizer.encode(full_text)
            self.encoded_texts.append(encoded)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.encoded_texts[idx]


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, 
                      allowed_max_length=None, device="cpu"):
    """Custom collate function for instruction finetuning.

    Key difference from pretraining: we only compute loss on the
    response tokens, not the instruction tokens.
    """
    # Find longest sequence in batch
    batch_max_length = max(len(item) + 1 for item in batch)
    
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        # Add <|endoftext|> token
        new_item += [pad_token_id]
        # Pad to batch max length
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        
        # Inputs: all tokens except last
        inputs = torch.tensor(padded[:-1])
        # Targets: all tokens except first (shifted by 1)
        targets = torch.tensor(padded[1:])

        # Mask out all tokens except response tokens in targets
        # Replace pad tokens with ignore_index
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # Optionally truncate to max length
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)

    return inputs_tensor, targets_tensor


def create_instruction_dataloader(data, batch_size=8, shuffle=True):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = InstructionDataset(data, tokenizer)
    
    from functools import partial
    collate_fn = partial(
        custom_collate_fn,
        device="cpu",
        allowed_max_length=1024
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn
    )
    return dataloader
```

## Instruction Finetuning Training Loop

The training loop is similar to pretraining, but with a key difference: **we only compute loss on response tokens**:

```python
def finetune_instructions(model, train_loader, val_loader, optimizer, device,
                          num_epochs, eval_freq, eval_iter, 
                          start_context, tokenizer):
    train_losses, val_losses = [], []
    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()

            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)

            logits = model(input_batch)
            
            # Cross-entropy with ignore_index for masked tokens
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1),
                target_batch.flatten(),
                ignore_index=-100  # Ignore masked tokens
            )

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
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Generate sample response
        generate_instruction_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses
```

## Complete Instruction Finetuning Example

```python
import torch
import json
import tiktoken
from code.model import GPTModel, GPT_CONFIG_SMALL
from code.generation import generate_text_temperature

# Sample instruction dataset
instruction_data = [
    {
        "instruction": "Translate the following to French.",
        "input": "Hello, how are you?",
        "output": "Bonjour, comment allez-vous?"
    },
    {
        "instruction": "What is 2 + 2?",
        "input": "",
        "output": "2 + 2 equals 4."
    },
    {
        "instruction": "Name three primary colors.",
        "input": "",
        "output": "The three primary colors are red, blue, and yellow."
    },
    {
        "instruction": "Reverse this string.",
        "input": "hello",
        "output": "olleh"
    },
    {
        "instruction": "Translate to Spanish.",
        "input": "Good morning",
        "output": "Buenos días"
    },
] * 20  # Repeat for more training data

# Split into train/val
split_idx = int(0.85 * len(instruction_data))
train_data = instruction_data[:split_idx]
val_data = instruction_data[split_idx:]

# Create data loaders
train_loader = create_instruction_dataloader(train_data, batch_size=4, shuffle=True)
val_loader = create_instruction_dataloader(val_data, batch_size=4, shuffle=False)

# Create model
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_SMALL)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Optimizer with lower LR for finetuning
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.1)

# Finetune
tokenizer = tiktoken.get_encoding("gpt2")
finetune_instructions(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=5, eval_freq=5, eval_iter=1,
    start_context=format_input(instruction_data[0]),
    tokenizer=tokenizer
)

# Test instruction following
def generate_instruction_response(model, tokenizer, instruction, input_text="", 
                                   max_new_tokens=100, device="cpu"):
    entry = {"instruction": instruction, "input": input_text, "output": ""}
    prompt = format_input(entry) + "\n\n### Response:\n"
    
    encoded = tokenizer.encode(prompt)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        output = generate_text_temperature(
            model, encoded_tensor, max_new_tokens=max_new_tokens,
            context_size=1024, temperature=0.8, top_k=50
        )
    
    decoded = tokenizer.decode(output.squeeze(0).tolist())
    # Extract only the response part
    response = decoded.split("### Response:")[-1].strip()
    model.train()
    return response

# Test
response = generate_instruction_response(
    model, tokenizer,
    instruction="Translate to French.",
    input_text="Thank you",
    device=device
)
print(f"Response: {response}")
```

## Evaluating Instruction Following

### Manual Evaluation

```python
test_instructions = [
    {"instruction": "What is the capital of Japan?", "input": ""},
    {"instruction": "Count from 1 to 5.", "input": ""},
    {"instruction": "Translate to German.", "input": "Good night"},
]

for test in test_instructions:
    response = generate_instruction_response(
        model, tokenizer, test["instruction"], test["input"], device=device
    )
    print(f"Instruction: {test['instruction']}")
    if test["input"]:
        print(f"Input: {test['input']}")
    print(f"Response: {response}")
    print("-" * 60)
```

### Automated Evaluation (Using Another LLM)

```python
# Pseudo-code for LLM-based evaluation
# In practice, you'd use an API like Ollama or GPT-4

def evaluate_response(instruction, response, reference, evaluator_model):
    """Use a stronger LLM to score response quality."""
    eval_prompt = f"""
Given the instruction, reference response, and model response,
score the model response from 0 to 100 based on correctness and helpfulness.

Instruction: {instruction}
Reference: {reference}
Model Response: {response}

Score (0-100):
"""
    # score = evaluator_model.generate(eval_prompt)
    # return score
    pass
```

## Building a Simple Chatbot Interface

```python
def chat_interface(model, tokenizer, device):
    """Simple command-line chatbot interface."""
    print("Instruction-following chatbot (type 'quit' to exit)")
    print("=" * 60)

    while True:
        instruction = input("\nYou: ").strip()
        if instruction.lower() == "quit":
            break

        input_text = input("Context (optional, press Enter to skip): ").strip()

        response = generate_instruction_response(
            model, tokenizer, instruction, input_text, device=device
        )
        print(f"\nBot: {response}")

# Uncomment to run:
# chat_interface(model, tokenizer, device)
```

## Exercises

### Exercise 7.1: Create Your Own Instruction Dataset

Create a dataset of at least 50 instruction-response pairs for a specific domain (e.g., cooking recipes, programming help, math tutoring). Format them correctly and finetune the model.

### Exercise 7.2: Prompt Template Variations

Experiment with different prompt templates:
1. The one shown above (Instruction/Input/Response)
2. Alpaca format
3. ChatML format (`<|im_start|>user...<|im_end|>`)
4. Simple Q&A format

Compare which format works best for your dataset.

### Exercise 7.3: Response-Only Loss

Verify that the model only learns from response tokens by:
1. Training with full-sequence loss
2. Training with response-only loss
3. Comparing the results

Which approach gives better instruction-following?

### Exercise 7.4: Multi-Turn Conversations

Extend the dataset format to support multi-turn conversations:
```json
{
  "conversation": [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "2+2 equals 4."},
    {"role": "user", "content": "And 3+3?"},
    {"role": "assistant", "content": "3+3 equals 6."}
  ]
}
```

### Exercise 7.5: Instruction Following Benchmark

Create a test set of 20 diverse instructions. Evaluate the model before and after finetuning. Measure:
- Accuracy (correct responses)
- Helpfulness (subjective 1-5 rating)
- Instruction adherence (did it follow the format?)

## Summary

- **Instruction finetuning** teaches models to follow commands
- **Prompt templates** format instructions consistently
- **Response-only loss** focuses learning on the output tokens
- **Custom collate functions** handle variable-length sequences
- **Lower learning rates** (1e-5 vs 1e-4) are typical for finetuning
- Evaluation can be manual or automated using stronger LLMs

## Next Steps

Continue to [Chapter 8: Advanced Topics](../08-advanced-topics/README.md) for LoRA, KV caching, and optimization techniques!

---

**Reference**: Chapter 7 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka
