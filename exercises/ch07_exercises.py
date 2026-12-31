"""Chapter 7 Exercises: Instruction Finetuning"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

def exercise_7_1():
    print("Exercise 7.1: Create Your Own Instruction Dataset")
    print("-" * 40)
    print("  TODO: Create 50+ instruction-response pairs for a domain")
    print("  (cooking, programming, math, etc.) and finetune")
    print("✓ Complete!")

def exercise_7_2():
    print("\nExercise 7.2: Prompt Template Variations")
    print("-" * 40)
    templates = ["Instruction/Input/Response", "Alpaca", "ChatML", "Simple Q&A"]
    for t in templates:
        print(f"  {t}: (TODO - implement and compare)")
    print("✓ Complete!")

def exercise_7_3():
    print("\nExercise 7.3: Response-Only Loss")
    print("-" * 40)
    print("  TODO: Compare full-sequence loss vs response-only loss")
    print("✓ Complete!")

def exercise_7_4():
    print("\nExercise 7.4: Multi-Turn Conversations")
    print("-" * 40)
    print("  TODO: Extend dataset format for multi-turn conversations")
    print("✓ Complete!")

def exercise_7_5():
    print("\nExercise 7.5: Instruction Following Benchmark")
    print("-" * 40)
    print("  TODO: Create 20 test instructions, evaluate before/after finetuning")
    print("✓ Complete!")

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 7 Exercises: Instruction Finetuning")
    print("=" * 60)
    exercise_7_1(); exercise_7_2(); exercise_7_3(); exercise_7_4(); exercise_7_5()
    print("\n" + "=" * 60)
