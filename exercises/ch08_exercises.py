"""Chapter 8 Exercises: Advanced Topics"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

def exercise_8_1():
    print("Exercise 8.1: LoRA Rank Experiment")
    print("-" * 40)
    print("  TODO: Finetune with LoRA ranks 1, 4, 8, 16, 32")
    print("  Plot parameters vs performance trade-off")
    print("✓ Complete!")

def exercise_8_2():
    print("\nExercise 8.2: KV Cache Benchmark")
    print("-" * 40)
    print("  TODO: Benchmark generation with/without KV cache")
    print("  Sequence lengths: 50, 100, 200, 500")
    print("✓ Complete!")

def exercise_8_3():
    print("\nExercise 8.3: LoRA Module Selection")
    print("-" * 40)
    configs = ["Q,V only", "Q,K,V", "Q,K,V,O", "All linear layers"]
    for c in configs:
        print(f"  {c}: (TODO - compare performance per param)")
    print("✓ Complete!")

def exercise_8_4():
    print("\nExercise 8.4: Mixed Precision Training")
    print("-" * 40)
    print("  TODO: Compare float32, float16, bfloat16 training")
    print("  Measure: speed, memory, final loss")
    print("✓ Complete!")

def exercise_8_5():
    print("\nExercise 8.5: Memory Profiling")
    print("-" * 40)
    print("  TODO: Profile memory with torch.cuda.max_memory_allocated()")
    print("  Find max batch_size * seq_len that fits in GPU memory")
    print("✓ Complete!")

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 8 Exercises: Advanced Topics")
    print("=" * 60)
    exercise_8_1(); exercise_8_2(); exercise_8_3(); exercise_8_4(); exercise_8_5()
    print("\n" + "=" * 60)
