# Chapter 1: Introduction to Large Language Models

## What You'll Learn

- What large language models (LLMs) are and how they work
- The transformer architecture at a high level
- The roadmap for building an LLM from scratch
- Key terminology and concepts

## What is a Large Language Model?

A **Large Language Model (LLM)** is a deep neural network designed to understand, generate, and manipulate human language. LLMs like GPT, Llama, and Claude are trained on vast amounts of text data and learn statistical patterns in language.

At their core, LLMs are **next-token predictors**: given a sequence of tokens (words or subwords), they predict the probability distribution of the next token.

```
Input:  "The cat sat on the"
Output: {"mat": 0.45, "floor": 0.23, "chair": 0.12, ...}
```

By repeatedly predicting the next token and appending it to the sequence, LLMs can generate coherent, contextually relevant text.

## The Transformer Architecture

The transformer architecture, introduced in the paper ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), is the foundation of modern LLMs.

### High-Level Overview

```
┌─────────────────────────────────────────┐
│              Input Text                  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│           Tokenization                   │
│     "Hello world" → [15496, 995]        │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│       Token + Position Embeddings        │
│         (convert IDs to vectors)         │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│                                          │
│   ┌──────────────────────────────────┐   │
│   │       Transformer Block × N      │   │
│   │  ┌────────────────────────────┐  │   │
│   │  │  Multi-Head Self-Attention  │  │   │
│   │  └──────────────┬─────────────┘  │   │
│   │                 │                │   │
│   │                 ▼                │   │
│   │  ┌────────────────────────────┐  │   │
│   │  │    Feed-Forward Network     │  │   │
│   │  └────────────────────────────┘  │   │
│   └──────────────────────────────────┘   │
│                                          │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│         Output Projection                │
│    (vectors → vocabulary probabilities)  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│           Next Token Prediction          │
└─────────────────────────────────────────┘
```

### Key Components

| Component | Purpose |
|-----------|---------|
| **Tokenization** | Convert raw text into integer token IDs |
| **Embeddings** | Map token IDs to dense vector representations |
| **Self-Attention** | Allow tokens to interact with each other |
| **Feed-Forward** | Process each position independently |
| **Layer Norm** | Stabilize training |
| **Residual Connections** | Enable gradient flow through deep networks |

## The GPT Family

GPT (Generative Pre-trained Transformer) models are **decoder-only** transformers trained for **causal language modeling**:

- **Decoder-only**: Only the decoder part of the original transformer (no encoder)
- **Causal**: Each token can only attend to previous tokens (not future ones)
- **Autoregressive**: Generate text one token at a time, feeding output back as input

### Model Sizes

| Model | Parameters | Layers | Embedding Dim | Heads |
|-------|-----------|--------|---------------|-------|
| GPT-2 Small | 124M | 12 | 768 | 12 |
| GPT-2 Medium | 355M | 24 | 1024 | 16 |
| GPT-2 Large | 774M | 36 | 1280 | 20 |
| GPT-2 XL | 1558M | 48 | 1600 | 25 |

In this tutorial, we'll build a GPT-2 Small (124M) style model, then scale down for faster experimentation.

## Training Paradigms

### 1. Pretraining (Chapter 5)

Train on vast amounts of unlabeled text to learn language patterns:

```
Text: "The cat sat on the mat"
Training pairs:
  Input:  "The cat sat on the"     → Target: "mat"
  Input:  "The cat sat on"         → Target: "the"
  Input:  "The cat sat"            → Target: "on"
```

**Objective**: Minimize cross-entropy loss between predicted and actual next tokens.

### 2. Classification Finetuning (Chapter 6)

Adapt the pretrained model for a specific classification task:

```
Input: "This movie was amazing!"  → Output: "Positive" (label)
```

### 3. Instruction Finetuning (Chapter 7)

Teach the model to follow instructions and respond helpfully:

```
Instruction: "Translate 'hello' to French"
Response: "Bonjour"
```

## Roadmap

Here's what we'll build in each chapter:

| Chapter | What We Build | Key Concepts |
|---------|--------------|--------------|
| 2 | Tokenizer + Data Loader | BPE, embeddings, sliding window |
| 3 | Attention Mechanisms | Q/K/V, causal masking, multi-head |
| 4 | GPT Model | Transformer blocks, layer norm, residual connections |
| 5 | Training Loop | Cross-entropy loss, AdamW, text generation |
| 6 | Classification Head | Finetuning, label prediction |
| 7 | Instruction Dataset | Prompt formatting, response generation |
| 8 | Optimizations | LoRA, KV caching, mixed precision |

## Key Terminology

| Term | Definition |
|------|-----------|
| **Token** | A unit of text (word, subword, or character) |
| **Vocabulary** | The set of all unique tokens the model knows |
| **Embedding** | A dense vector representation of a token |
| **Context window** | Maximum number of tokens the model can process at once |
| **Hidden dimension** | Size of the embedding vectors (e.g., 768 for GPT-2 Small) |
| **Attention head** | Independent attention mechanism running in parallel |
| **Batch size** | Number of sequences processed simultaneously |
| **Epoch** | One complete pass through the training data |
| **Loss** | Measure of how wrong the model's predictions are |
| **Gradient** | Direction and magnitude for updating model weights |

## Exercise 1.1: Conceptual Understanding

Answer the following questions:

1. What is the primary task that LLMs are trained to perform?
2. Why is causal masking important in GPT models?
3. What is the difference between pretraining and finetuning?
4. How does the number of attention heads affect the model?

<details>
<summary><b>Click to reveal answers</b></summary>

1. **Next-token prediction**: Given a sequence of tokens, predict the probability distribution of the next token.
2. **Causal masking** prevents the model from "cheating" by looking at future tokens during training. This ensures the model learns to predict based only on past context, matching how it will be used during inference.
3. **Pretraining** teaches general language patterns from unlabeled text. **Finetuning** adapts those patterns for specific tasks using labeled data.
4. **More attention heads** allow the model to attend to different representation subspaces simultaneously. Each head can learn different types of relationships (e.g., syntactic vs. semantic).

</details>

## Exercise 1.2: Explore the Architecture

Draw a diagram of the GPT architecture showing:
- Input text
- Tokenization step
- Embedding layers (token + position)
- At least one transformer block with attention and feed-forward sub-layers
- Output projection
- Next token prediction

Compare your diagram with the one at the top of this chapter.

## Summary

- LLMs are **next-token predictors** built on the **transformer architecture**
- GPT models are **decoder-only**, **causal**, and **autoregressive**
- Training involves **pretraining** on unlabeled text, then **finetuning** for specific tasks
- We'll build a complete GPT model across the next 7 chapters

## Next Steps

Continue to [Chapter 2: Text Data & Tokenization](../02-text-data-tokenization/README.md) to start building!

---

**Reference**: Chapter 1 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka
