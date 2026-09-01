"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task 6: Three-Seed Baseline Experiment Runner

This module is an EXPERIMENT ORCHESTRATOR ONLY. It calls the existing,
already-tested functions in data.py, model.py (indirectly, via train.py),
train.py, evaluate.py, and metrics.py -- it does NOT reimplement the MLP,
the training loop, the evaluation loop, the accuracy-matrix calculation,
or the forgetting/accuracy formulas. Those responsibilities stay where
they already live.

NOTE ON metrics.py INTERFACE: this runner calls into metrics.py through
`compute_metrics_for_matrix()`, which supports either a single
`calculate_metrics(matrix)` function or the two separate functions
`final_average_accuracy(matrix)` / `average_forgetting(matrix)`. If your
actual metrics.py uses different function names, only that one adapter
function needs to change -- nothing else in this file depends on it.
"""

import csv
import os
import statistics
import traceback
from typing import Dict, List, Tuple

import torch

from data import setup_split_mnist
from train import train_sequential
from evaluate import (
    build_accuracy_matrix,
    verify_accuracy_matrix,
    print_accuracy_matrix,
    save_accuracy_matrix_csv,
    get_device,
)
import metrics as metrics_module


# Fixed by the assignment -- do not randomly choose seeds.
SEEDS = [42, 123, 456]
RESULTS_DIR = "results"


def compute_metrics_for_matrix(matrix: List[List[float]]) -> Tuple[float, float]:
    """
    Adapter that calls into the EXISTING metrics.py functions -- it does
    NOT reimplement the final-average-accuracy or forgetting formulas.

    Supports either interface metrics.py may expose:
        - metrics.calculate_metrics(matrix) -> dict with keys
          "final_average_accuracy"/"average_forgetting", or a
          (accuracy, forgetting) tuple
        - metrics.final_average_accuracy(matrix) and
          metrics.average_forgetting(matrix) as two separate functions
    """
    if hasattr(metrics_module, "calculate_metrics"):
        result = metrics_module.calculate_metrics(matrix)
        if isinstance(result, dict):
            return result["final_average_accuracy"], result["average_forgetting"]
        accuracy, forgetting = result
        return accuracy, forgetting

    accuracy = metrics_module.final_average_accuracy(matrix)
    forgetting = metrics_module.average_forgetting(matrix)
    return accuracy, forgetting


def run_single_seed(seed: int, device: torch.device) -> Dict:
    """
    Run the full baseline pipeline for ONE seed:

        setup_split_mnist(seed)
                |
              tasks
                |
        train_sequential(seed, tasks=tasks)  -> checkpoints
                |
        build_accuracy_matrix(checkpoints, tasks, device) -> matrix
                |
        verify_accuracy_matrix(matrix)
                |
        save_accuracy_matrix_csv(matrix, ...)
                |
        compute_metrics_for_matrix(matrix) -> (accuracy, forgetting)

    `tasks` is created exactly once here and passed by reference into both
    train_sequential() and build_accuracy_matrix(), so training and
    evaluation for this seed share a single source of truth for the
    dataset/loaders -- no second, independent Split-MNIST setup is built.
    """
    print("=" * 60)
    print(f"Running baseline -- seed {seed}")
    print("=" * 60)

    # Step 1: build the tasks ONCE for this seed.
    tasks = setup_split_mnist(seed=seed)

    # Step 2: train sequentially on the SAME tasks object. No architecture,
    # optimizer, or hyperparameter overrides are passed -- train_sequential
    # uses its own fixed baseline configuration untouched.
    training_result = train_sequential(seed=seed, tasks=tasks)
    checkpoints = training_result["checkpoints"]

    # Step 3: build the accuracy matrix using the SAME tasks object, so the
    # test loaders evaluated against are the exact ones used during setup.
    matrix = build_accuracy_matrix(checkpoints, tasks, device)

    # Step 4: verify before saving. This raises on failure (AssertionError)
    # and is deliberately NOT caught here, so an invalid matrix stops the
    # experiment rather than being silently saved.
    verify_accuracy_matrix(matrix)
    print_accuracy_matrix(matrix)

    # Step 5: save this seed's own CSV file -- never overwritten by other seeds.
    csv_path = os.path.join(RESULTS_DIR, f"baseline_seed_{seed}.csv")
    save_accuracy_matrix_csv(matrix, csv_path)

    # Step 6: compute metrics via the existing metrics.py functions only.
    final_accuracy, forgetting = compute_metrics_for_matrix(matrix)

    # Step 7: print per-seed results.
    print(f"\n{'=' * 40}")
    print(f"Seed {seed}")
    print(f"{'=' * 40}\n")
    print(f"Final Average Accuracy: {final_accuracy:.4f} ({final_accuracy * 100:.2f}%)")
    print(f"Average Forgetting:     {forgetting:.4f} ({forgetting * 100:.2f}%)\n")

    return {
        "seed": seed,
        "matrix": matrix,
        "final_average_accuracy": final_accuracy,
        "average_forgetting": forgetting,
    }


def summarize_across_seeds(seed_results: List[Dict]) -> Dict:
    """
    Compute mean and sample standard deviation across the three seeds, for
    both metrics, using full (unrounded) precision. Rounding only happens
    at print/save time.
    """
    accuracies = [r["final_average_accuracy"] for r in seed_results]
    forgettings = [r["average_forgetting"] for r in seed_results]

    return {
        "accuracy_mean": statistics.mean(accuracies),
        "accuracy_std": statistics.stdev(accuracies),
        "forgetting_mean": statistics.mean(forgettings),
        "forgetting_std": statistics.stdev(forgettings),
    }


def save_summary_csv(seed_results: List[Dict], summary: Dict, filepath: str) -> None:
    """
    Save results/baseline_summary.csv with one row per seed plus a final
    "mean" row and a "std" row, using full (unrounded) precision values.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "final_average_accuracy", "average_forgetting"])

        for r in seed_results:
            writer.writerow([r["seed"], r["final_average_accuracy"], r["average_forgetting"]])

        writer.writerow(["mean", summary["accuracy_mean"], summary["forgetting_mean"]])
        writer.writerow(["std", summary["accuracy_std"], summary["forgetting_std"]])

    print(f"Summary saved to: {filepath}")


def run_baseline_experiment(seeds: List[int] = SEEDS) -> Dict:
    """
    Run the complete three-seed baseline experiment end to end.

    If any seed raises an exception, print which seed failed and the full
    traceback, then stop the experiment immediately (re-raise) rather than
    silently continuing with a partial/misleading summary.
    """
    device = get_device()
    print(f"Device: {device}\n")

    seed_results = []
    for seed in seeds:
        try:
            result = run_single_seed(seed, device)
            seed_results.append(result)
        except Exception as exc:
            print(f"\n[FAILED] Seed {seed} raised an exception:")
            traceback.print_exc()
            raise RuntimeError(f"Baseline experiment stopped: seed {seed} failed.") from exc

    summary = summarize_across_seeds(seed_results)

    print("=" * 40)
    print("Three-Seed Baseline Summary")
    print("=" * 40 + "\n")
    print("Final Average Accuracy:")
    print(f"  Mean: {summary['accuracy_mean']:.4f}")
    print(f"  Std:  {summary['accuracy_std']:.4f}\n")
    print("Average Forgetting:")
    print(f"  Mean: {summary['forgetting_mean']:.4f}")
    print(f"  Std:  {summary['forgetting_std']:.4f}")

    summary_path = os.path.join(RESULTS_DIR, "baseline_summary.csv")
    save_summary_csv(seed_results, summary, summary_path)

    return {"seed_results": seed_results, "summary": summary}


if __name__ == "__main__":
    run_baseline_experiment()