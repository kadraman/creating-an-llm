# Creating an LLM from Scratch

A comprehensive, self-contained tutorial for building a GPT-like Large Language Model from scratch using PyTorch. Inspired by [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).

## Quick Start

```bash
# Clone and setup
git clone https://github.com/kadraman/creating-an-llm.git
cd creating-an-llm
pip install -r requirements.txt
pip install -e .

# Verify installation
python -m pytest tests/ -v

# Run examples
python tutorials/02-text-data-tokenization/tokenizer_example.py
python tutorials/03-attention-mechanisms/attention_example.py
python tutorials/04-gpt-architecture/gpt_example.py
python tutorials/05-pretraining/train_example.py --quick
```

## Tutorial Chapters

| # | Chapter | Topics |
|---|---------|--------|
| 1 | [Introduction](tutorials/01-introduction/README.md) | LLM basics, transformer overview |
| 2 | [Text Data & Tokenization](tutorials/02-text-data-tokenization/README.md) | BPE, embeddings, data loaders |
| 3 | [Attention Mechanisms](tutorials/03-attention-mechanisms/README.md) | Self-attention, causal masking, multi-head |
| 4 | [GPT Architecture](tutorials/04-gpt-architecture/README.md) | Transformer blocks, layer norm, residual connections |
| 5 | [Pretraining](tutorials/05-pretraining/README.md) | Training loop, loss, generation strategies |
| 6 | [Classification Finetuning](tutorials/06-classification-finetuning/README.md) | Classification head, pooling strategies |
| 7 | [Instruction Finetuning](tutorials/07-instruction-finetuning/README.md) | Prompt templates, response-only loss |
| 8 | [Advanced Topics](tutorials/08-advanced-topics/README.md) | LoRA, KV cache, mixed precision |

## Project Structure

```
creating-an-llm/
├── code/              # Shared library (tokenizer, attention, model, training)
├── tutorials/         # 8 step-by-step tutorial chapters
├── exercises/         # Practice problems + solutions
├── tests/             # Unit tests
├── data/              # Sample training texts
└── requirements.txt   # Dependencies
```

## What You'll Build

- BPE tokenizer and data pipeline
- Causal multi-head attention
- Complete GPT transformer model
- Pretraining loop with LR scheduling
- Text generation (greedy, temperature, top-k, top-p)
- Classification and instruction finetuning
- LoRA and KV cache optimizations

## Requirements

- Python 3.9+
- PyTorch 2.0+
- 8GB RAM (GPU optional)

## License

Apache License 2.0

## Acknowledgments

Inspired by [Sebastian Raschka's LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) and the book *"Build a Large Language Model (From Scratch)"*.
