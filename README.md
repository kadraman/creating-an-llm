# Creating an LLM from Scratch

A comprehensive, self-contained tutorial for building a GPT-like Large Language Model from scratch using PyTorch. This tutorial is inspired by and references the excellent work in [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) and the book *"Build a Large Language Model (From Scratch)"* by Sebastian Raschka.

## What You'll Build

By the end of this tutorial, you will have built a complete GPT-style language model including:

- A **tokenizer** (BPE-based) for converting text to tokens
- A **data pipeline** for efficiently loading and batching text data
- **Causal self-attention** and **multi-head attention** mechanisms
- A complete **GPT transformer architecture** with layer normalization, feed-forward networks, and residual connections
- A **training loop** for pretraining on unlabeled text
- A **text generation** system with temperature scaling and top-k sampling
- **Classification finetuning** for downstream tasks
- **Instruction finetuning** for building a chat-like assistant
- **Advanced techniques** like LoRA and KV caching

## Prerequisites

- **Python 3.9+**
- **PyTorch 2.0+** (basic familiarity helpful but not required)
- **Basic Python programming** skills
- A computer with at least 8GB RAM (GPU optional but recommended for faster training)

## Hardware Requirements

All code is designed to run on a conventional laptop. A GPU (CUDA or Apple Silicon MPS) will significantly speed up training but is not required. The code automatically detects and uses available hardware.

## Table of Contents

| # | Chapter | Description | Est. Time |
|---|---------|-------------|-----------|
| 1 | [Introduction to LLMs](tutorials/01-introduction/README.md) | What are LLMs, the transformer architecture, and the roadmap | 30 min |
| 2 | [Text Data & Tokenization](tutorials/02-text-data-tokenization/README.md) | Tokenization strategies, BPE, embedding layers, and data loaders | 2 hours |
| 3 | [Attention Mechanisms](tutorials/03-attention-mechanisms/README.md) | Self-attention, causal attention, and multi-head attention | 2 hours |
| 4 | [GPT Model Architecture](tutorials/04-gpt-architecture/README.md) | Building the complete GPT model from scratch | 2 hours |
| 5 | [Pretraining on Unlabeled Data](tutorials/05-pretraining/README.md) | Training loop, loss functions, and text generation | 3 hours |
| 6 | [Classification Finetuning](tutorials/06-classification-finetuning/README.md) | Adapting the LLM for text classification tasks | 2 hours |
| 7 | [Instruction Finetuning](tutorials/07-instruction-finetuning/README.md) | Teaching the model to follow instructions | 2 hours |
| 8 | [Advanced Topics](tutorials/08-advanced-topics/README.md) | LoRA, KV caching, and performance optimization | 2 hours |

**Total estimated time:** ~15-16 hours

## Project Structure

```
creating-an-llm/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── setup.py                           # Package installation
├── code/                              # Shared library code
│   ├── __init__.py
│   ├── tokenizer.py                   # Tokenization utilities
│   ├── attention.py                   # Attention mechanisms
│   ├── model.py                       # GPT model architecture
│   ├── training.py                    # Training utilities
│   ├── generation.py                  # Text generation
│   └── utils.py                       # Helper functions
├── tutorials/                         # Step-by-step tutorials
│   ├── 01-introduction/
│   ├── 02-text-data-tokenization/
│   ├── 03-attention-mechanisms/
│   ├── 04-gpt-architecture/
│   ├── 05-pretraining/
│   ├── 06-classification-finetuning/
│   ├── 07-instruction-finetuning/
│   └── 08-advanced-topics/
├── exercises/
│   ├── README.md                      # Exercise index
│   └── solutions/                     # Exercise solutions
├── tests/                             # Unit tests
├── data/
│   └── sample_texts/                  # Sample training data
└── notebooks/                         # Jupyter notebooks (optional)
```

## Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/kadraman/creating-an-llm.git
cd creating-an-llm

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

### 2. Verify Installation

```bash
python -m pytest tests/ -v
```

### 3. Start with Chapter 1

```bash
cd tutorials/01-introduction
# Read the README.md and follow along
```

## How to Use This Tutorial

Each chapter follows a consistent structure:

1. **README.md** — Conceptual explanation with diagrams and math
2. **Code files** — Runnable Python implementations
3. **Exercises** — Practice problems to reinforce learning
4. **Solutions** — Reference implementations (in `exercises/solutions/`)

### Recommended Approach

- **Read** the chapter README first to understand the concepts
- **Run** the example code to see it in action
- **Complete** the exercises before looking at solutions
- **Experiment** by modifying hyperparameters and observing effects

## Running the Code

### Run a specific tutorial example:

```bash
# Chapter 2: Tokenization
python tutorials/02-text-data-tokenization/tokenizer_example.py

# Chapter 3: Attention
python tutorials/03-attention-mechanisms/attention_example.py

# Chapter 4: GPT Model
python tutorials/04-gpt-architecture/gpt_example.py

# Chapter 5: Pretraining (requires more compute)
python tutorials/05-pretraining/train_example.py
```

### Run tests:

```bash
# All tests
python -m pytest tests/ -v

# Specific module
python -m pytest tests/test_attention.py -v
```

### Run exercises:

```bash
# Try an exercise (skeletons provided)
python exercises/ch02_exercises.py

# Check your solution against the reference
python exercises/solutions/ch02_solutions.py
```

## Key Concepts Covered

### Tokenization
- Word-level, subword, and character-level tokenization
- Byte Pair Encoding (BPE)
- Special tokens and vocabulary management
- Token embedding layers

### Attention Mechanisms
- Scaled dot-product attention
- Causal (masked) self-attention
- Multi-head attention
- Query, Key, Value projections

### GPT Architecture
- Transformer blocks
- Layer normalization
- Feed-forward networks (GELU activation)
- Residual (shortcut) connections
- Position embeddings

### Training
- Cross-entropy loss for language modeling
- AdamW optimizer
- Learning rate scheduling
- Gradient clipping
- Training/validation splits

### Generation
- Greedy decoding
- Temperature scaling
- Top-k sampling
- Beam search (bonus)

### Finetuning
- Classification head
- Instruction/response formatting
- LoRA (Low-Rank Adaptation)

## Dependencies

Core dependencies:
- `torch >= 2.0.0` — Deep learning framework
- `tiktoken >= 0.5.0` — BPE tokenizer from OpenAI
- `numpy >= 1.24.0` — Numerical computing
- `matplotlib >= 3.7.0` — Plotting and visualization
- `tqdm >= 4.65.0` — Progress bars

Optional dependencies:
- `jupyter` — For notebook examples
- `pytest` — For running tests
- `pandas` — For data manipulation

See [requirements.txt](requirements.txt) for the full list.

## Reference & Acknowledgments

This tutorial is heavily inspired by:

- **[LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)** by Sebastian Raschka — The definitive open-source resource for building LLMs from scratch
- **["Build a Large Language Model (From Scratch)"](https://www.manning.com/books/build-a-large-language-model-from-scratch)** — The accompanying book published by Manning
- **["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)** — The original transformer paper by Vaswani et al.
- **["Language Models are Few-Shot Learners"](https://arxiv.org/abs/2005.14165)** — The GPT-3 paper by Brown et al.

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## Support

If you find this tutorial helpful, please consider:
- Starring the repository
- Sharing it with others
- Contributing improvements

---

**Happy learning!** 🚀
