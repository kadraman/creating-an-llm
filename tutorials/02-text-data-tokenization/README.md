# Chapter 2: Working with Text Data & Tokenization

## What You'll Learn

- How to convert raw text into numerical representations
- Different tokenization strategies (word-level, subword, character-level)
- Byte Pair Encoding (BPE) and how GPT tokenizers work
- Building embedding layers for tokens and positions
- Creating efficient data loaders for training

## Why Tokenization Matters

Neural networks operate on numbers, not text. **Tokenization** is the process of converting raw text into integer IDs that the model can process.

```
"Hello world" → [15496, 995]  (token IDs)
      ↓
[0.23, -1.45, 0.67, ...]  (embeddings)
```

## Tokenization Strategies

### 1. Word-Level Tokenization

Split text on whitespace and punctuation:

```python
"Hello, world!" → ["Hello", ",", "world", "!"]
```

**Pros**: Simple, interpretable
**Cons**: Large vocabulary, can't handle unknown words

### 2. Character-Level Tokenization

Split text into individual characters:

```python
"Hello" → ["H", "e", "l", "l", "o"]
```

**Pros**: Small vocabulary, handles any text
**Cons**: Very long sequences, loses word-level semantics

### 3. Subword Tokenization (BPE)

Split text into frequent subword units:

```python
"tokenization" → ["token", "ization"]
"unhappiness" → ["un", "happi", "ness"]
```

**Pros**: Balance between vocabulary size and sequence length, handles rare words
**Cons**: More complex to implement

**Byte Pair Encoding (BPE)** is the most popular subword tokenization method. It's used by GPT-2, GPT-3, Llama, and most modern LLMs.

## Building a Simple Tokenizer

Let's start with a simple regex-based tokenizer to understand the fundamentals:

```python
import re

text = "Hello, world! This is a test."

# Split on whitespace and punctuation
result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
result = [item.strip() for item in result if item.strip()]
print(result)
# ['Hello', ',', 'world', '!', 'This', 'is', 'a', 'test', '.']
```

### Creating a Vocabulary

```python
# Build vocabulary from all unique tokens
all_words = sorted(set(result))
vocab = {token: idx for idx, token in enumerate(all_words)}
print(vocab)
# {',': 0, '.': 1, '!': 2, 'Hello': 3, 'This': 4, 'a': 5, 'is': 6, 'test': 7, 'world': 8}
```

### Encoding and Decoding

```python
class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        return [self.str_to_int[s] for s in preprocessed]

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

# Usage
tokenizer = SimpleTokenizerV1(vocab)
ids = tokenizer.encode("Hello, world!")
print(ids)  # [3, 0, 8, 2]
print(tokenizer.decode(ids))  # "Hello, world!"
```

## Special Tokens

Real-world tokenizers need special tokens for:
- **Unknown words**: `<|unk|>` for tokens not in vocabulary
- **Document boundaries**: `<|endoftext|>` to separate documents
- **Padding**: `<|pad|>` for batching sequences of different lengths
- **Start/End**: `<|startoftext|>`, `<|endoftext|>`

```python
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        # Replace unknown tokens with <|unk|>
        preprocessed = [s if s in self.str_to_int else "<|unk|>" for s in preprocessed]
        return [self.str_to_int[s] for s in preprocessed]

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text
```

## Byte Pair Encoding (BPE) with tiktoken

For production use, we use **tiktoken** — OpenAI's fast BPE tokenizer:

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = "Hello, world! This is a test."
ids = tokenizer.encode(text)
print(ids)  # [15496, 11, 995, 0, 639, 307, 257, 220, 1932, 13]

# Decode back to text
print(tokenizer.decode(ids))  # "Hello, world! This is a test."

# Vocabulary size
print(tokenizer.n_vocab)  # 50257
```

### How BPE Works

1. Start with individual characters as tokens
2. Count frequency of adjacent token pairs
3. Merge the most frequent pair into a new token
4. Repeat until desired vocabulary size is reached

```
Initial: ["l", "o", "w", "e", "r"]
Step 1: "l" + "o" is frequent → merge to "lo"
Result: ["lo", "w", "e", "r"]
Step 2: "l" + "o" + "w" is frequent → merge to "low"
Result: ["low", "e", "r"]
Step 3: "e" + "r" is frequent → merge to "er"
Result: ["low", "er"]
```

## Token Embeddings

Once we have token IDs, we convert them to dense vectors using an **embedding layer**:

```python
import torch
import torch.nn as nn

vocab_size = 50257   # GPT-2 vocabulary size
emb_dim = 768        # GPT-2 Small embedding dimension

# Create embedding layer
token_embedding = nn.Embedding(vocab_size, emb_dim)

# Convert token IDs to embeddings
token_ids = torch.tensor([[15496, 11, 995]])  # "Hello, world"
embeddings = token_embedding(token_ids)
print(embeddings.shape)  # torch.Size([1, 3, 768])
```

Each token ID is mapped to a learnable vector of size `emb_dim`. These vectors are updated during training.

## Position Embeddings

Transformers process all tokens in parallel, so they need explicit position information:

```python
context_length = 1024  # Maximum sequence length
pos_embedding = nn.Embedding(context_length, emb_dim)

# Create position IDs
positions = torch.arange(seq_len)  # [0, 1, 2, ...]
pos_embeddings = pos_embedding(positions)

# Combine token and position embeddings
input_embeddings = token_embeddings + pos_embeddings
```

## Building a Dataset

For language modeling, we need input-target pairs where the target is the input shifted by one position:

```python
from torch.utils.data import Dataset, DataLoader
import tiktoken

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # Sliding window to create overlapping sequences
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
```

### How the Sliding Window Works

```
Text: "The quick brown fox jumps over the lazy dog"
Tokens: [1, 2, 3, 4, 5, 6, 7, 8, 9]

max_length=4, stride=2:

Sample 1: Input=[1,2,3,4],  Target=[2,3,4,5]
Sample 2: Input=[3,4,5,6],  Target=[4,5,6,7]
Sample 3: Input=[5,6,7,8],  Target=[6,7,8,9]
```

### Creating a DataLoader

```python
def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset, batch_size=batch_size,
        shuffle=shuffle, drop_last=drop_last
    )
    return dataloader

# Usage
with open("data/sample_texts/the_verdict.txt", "r") as f:
    raw_text = f.read()

dataloader = create_dataloader_v1(raw_text, batch_size=4, max_length=8, stride=4)

for inputs, targets in dataloader:
    print(f"Inputs shape: {inputs.shape}")   # (4, 8)
    print(f"Targets shape: {targets.shape}") # (4, 8)
    break
```

## Putting It All Together

Here's the complete data pipeline:

```python
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader

# 1. Load text
with open("data/sample_texts/the_verdict.txt", "r") as f:
    raw_text = f.read()

# 2. Initialize tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

# 3. Create dataset and dataloader
dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=128, stride=64
)

# 4. Create embedding layers
vocab_size = tokenizer.n_vocab  # 50257
emb_dim = 768
context_length = 128

token_emb = nn.Embedding(vocab_size, emb_dim)
pos_emb = nn.Embedding(context_length, emb_dim)

# 5. Process a batch
for input_ids, target_ids in dataloader:
    # input_ids shape: (batch_size, max_length)
    token_embeddings = token_emb(input_ids)  # (batch_size, max_length, emb_dim)
    positions = torch.arange(input_ids.shape[1])
    position_embeddings = pos_emb(positions)  # (max_length, emb_dim)
    
    # Combine
    embeddings = token_embeddings + position_embeddings
    print(f"Final embeddings shape: {embeddings.shape}")
    # (batch_size, max_length, emb_dim)
    break
```

## Exercises

### Exercise 2.1: Build a Character-Level Tokenizer

Create a tokenizer that splits text into individual characters. Build a vocabulary and implement encode/decode methods.

**Starter code:**
```python
class CharTokenizer:
    def __init__(self, text):
        # TODO: Build character vocabulary
        pass

    def encode(self, text):
        # TODO: Convert text to character IDs
        pass

    def decode(self, ids):
        # TODO: Convert IDs back to text
        pass
```

### Exercise 2.2: Compare Tokenization Strategies

Tokenize the same sentence using:
1. Word-level tokenization
2. Character-level tokenization
3. BPE (tiktoken GPT-2)

Compare the number of tokens produced by each method.

### Exercise 2.3: Sliding Window Parameters

Experiment with different `max_length` and `stride` values. How do they affect:
- The number of training samples
- The overlap between samples
- Memory usage

### Exercise 2.4: Custom Special Tokens

Extend `SimpleTokenizerV2` to support additional special tokens like `<|startoftext|>` and `<|padding|>`. Test with a multi-document input.

### Exercise 2.5: Embedding Visualization

Create a small embedding layer (vocab_size=100, emb_dim=16). Initialize it with random weights and visualize the embedding vectors using PCA or t-SNE.

## Summary

- **Tokenization** converts text to integer IDs that neural networks can process
- **BPE** is the standard subword tokenization method used by modern LLMs
- **Embedding layers** map token IDs to dense vectors
- **Position embeddings** provide sequence order information
- **Data loaders** efficiently batch and shuffle training data
- The **sliding window** approach creates input-target pairs for language modeling

## Next Steps

Continue to [Chapter 3: Attention Mechanisms](../03-attention-mechanisms/README.md) to learn how tokens interact with each other!

---

**Reference**: Chapter 2 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka
