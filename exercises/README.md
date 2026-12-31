# Exercises

This directory contains exercises for each chapter of the tutorial. Each exercise file contains skeleton code with TODO comments. Try to complete them before looking at the solutions!

## Structure

```
exercises/
├── README.md              # This file
├── ch02_exercises.py      # Chapter 2: Tokenization exercises
├── ch03_exercises.py      # Chapter 3: Attention exercises
├── ch04_exercises.py      # Chapter 4: GPT architecture exercises
├── ch05_exercises.py      # Chapter 5: Pretraining exercises
├── ch06_exercises.py      # Chapter 6: Classification exercises
├── ch07_exercises.py      # Chapter 7: Instruction finetuning exercises
├── ch08_exercises.py      # Chapter 8: Advanced topics exercises
└── solutions/
    ├── ch02_solutions.py
    ├── ch03_solutions.py
    ├── ch04_solutions.py
    ├── ch05_solutions.py
    ├── ch06_solutions.py
    ├── ch07_solutions.py
    └── ch08_solutions.py
```

## How to Use

1. **Read** the chapter README first
2. **Open** the exercise file for that chapter
3. **Complete** each TODO section
4. **Run** your code to test it
5. **Compare** with the solution only after attempting

```bash
# Try an exercise
python exercises/ch02_exercises.py

# Check the solution
python exercises/solutions/ch02_solutions.py
```

## Exercise Index

| Chapter | File | Topics |
|---------|------|--------|
| 2 | `ch02_exercises.py` | Character tokenizer, BPE comparison, sliding window, special tokens, embedding visualization |
| 3 | `ch03_exercises.py` | Cross-attention, attention analysis, head comparison, relative position bias, attention dropout |
| 4 | `ch04_exercises.py` | Parameter counting, architecture comparison, pre/post-LN, weight tying, generation strategies |
| 5 | `ch05_exercises.py` | Training from scratch, LR finder, overfitting test, generation analysis, checkpointing |
| 6 | `ch06_exercises.py` | Pooling strategies, dataset size, LR sweep, multi-class, confusion matrix, scratch vs finetune |
| 7 | `ch07_exercises.py` | Custom dataset, prompt templates, response-only loss, multi-turn, benchmark |
| 8 | `ch08_exercises.py` | LoRA rank, KV cache benchmark, module selection, mixed precision, memory profiling |
