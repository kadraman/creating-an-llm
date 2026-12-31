"""Chapter 6 Exercises: Classification Finetuning"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

def exercise_6_1():
    print("Exercise 6.1: Pooling Strategy Comparison")
    print("-" * 40)
    print("  TODO: Train classifiers with 'last', 'mean', 'first' pooling")
    print("  Compare accuracy. Which works best and why?")
    print("  (See tutorials/06-classification-finetuning/classification_example.py)")
    print("✓ Complete!")

def exercise_6_2():
    print("\nExercise 6.2: Dataset Size Impact")
    print("-" * 40)
    print("  TODO: Finetune on 100, 500, 1000, 5000 samples")
    print("  Plot accuracy vs dataset size")
    print("✓ Complete!")

def exercise_6_3():
    print("\nExercise 6.3: Learning Rate Sweep")
    print("-" * 40)
    for lr in [1e-6, 1e-5, 1e-4, 1e-3]:
        print(f"  LR={lr:.0e}: (TODO - record accuracy and stability)")
    print("✓ Complete!")

def exercise_6_4():
    print("\nExercise 6.4: Multi-Class Classification")
    print("-" * 40)
    print("  TODO: Extend binary classifier to 5 classes (1-5 star ratings)")
    print("✓ Complete!")

def exercise_6_5():
    print("\nExercise 6.5: Confusion Matrix")
    print("-" * 40)
    print("  TODO: Generate confusion matrix after training")
    print("  Identify commonly confused classes")
    print("✓ Complete!")

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 6 Exercises: Classification Finetuning")
    print("=" * 60)
    exercise_6_1(); exercise_6_2(); exercise_6_3(); exercise_6_4(); exercise_6_5()
    print("\n" + "=" * 60)
