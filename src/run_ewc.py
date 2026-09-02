"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task: Three-Seed EWC Experiment Runner

This module orchestrates the EWC experiment across three seeds,
matching the philosophy of run_baseline.py.

For each seed:
    1. Create Split-MNIST tasks once
    2. Train using EWC
    3. Build accuracy matrix using existing evaluation functions
    4. Compute metrics using existing metrics.py
    5. Save per-seed CSV and summary CSV
"""

import csv
import os
import statistics
import traceback
from typing import Dict, List, Tuple

import torch

from data import setup_split_mnist
from evaluate import (
    build_accuracy_matrix,
    verify_accuracy_matrix,
    print_accuracy_matrix,
    save_accuracy_matrix_csv,
    get_device,
)
from ewc import train_ewc, DEFAULT_LAMBDA
import metrics as metrics_module


# ---------------------------------------------------------------------------
# Fixed configuration
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456]
RESULTS_DIR = "results"
# Use the same lambda as in ewc.py's default, but make it explicit here
LAMBDA_EWC = DEFAULT_LAMBDA


def compute_metrics_for_matrix(matrix: List[List[float]]) -> Tuple[float, float]:
    """
    Adapter that calls into the EXISTING metrics.py functions.
    Supports either the dict interface or the individual function interface.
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


def run_single_seed(seed: int, device: torch.device, lambda_ewc: float = LAMBDA_EWC) -> Dict:
    """
    Run the EWC experiment for ONE seed.

    Steps:
        1. Build Split-MNIST tasks once
        2. Train with EWC (reusing the same tasks object)
        3. Build accuracy matrix using existing evaluation
        4. Save CSV
        5. Compute metrics
    """
    print("=" * 60)
    print(f"Running EWC -- seed {seed}")
    print("=" * 60)

    # Step 1: build the tasks ONCE for this seed
    tasks = setup_split_mnist(seed=seed)

    # Step 2: train with EWC using the same tasks object
    training_result = train_ewc(seed=seed, tasks=tasks, lambda_ewc=lambda_ewc)
    checkpoints = training_result["checkpoints"]

    # Step 3: build the accuracy matrix using the same tasks object
    matrix = build_accuracy_matrix(checkpoints, tasks, device)

    # Step 4: verify and print
    verify_accuracy_matrix(matrix)
    print_accuracy_matrix(matrix)

    # Step 5: save this seed's CSV
    csv_path = os.path.join(RESULTS_DIR, f"ewc_seed_{seed}.csv")
    save_accuracy_matrix_csv(matrix, csv_path)

    # Step 6: compute metrics using existing metrics.py
    final_accuracy, forgetting = compute_metrics_for_matrix(matrix)

    # Step 7: print per-seed results
    print(f"\n{'=' * 40}")
    print(f"Seed {seed} - EWC (lambda={lambda_ewc})")
    print(f"{'=' * 40}\n")
    print(f"Final Average Accuracy: {final_accuracy:.4f} ({final_accuracy * 100:.2f}%)")
    print(f"Average Forgetting:     {forgetting:.4f} ({forgetting * 100:.2f}%)\n")

    return {
        "seed": seed,
        "matrix": matrix,
        "final_average_accuracy": final_accuracy,
        "average_forgetting": forgetting,
        "lambda_ewc": lambda_ewc,
    }


def summarize_across_seeds(seed_results: List[Dict]) -> Dict:
    """
    Compute mean and sample standard deviation across the three seeds.
    """
    accuracies = [r["final_average_accuracy"] for r in seed_results]
    forgettings = [r["average_forgetting"] for r in seed_results]

    return {
        "accuracy_mean": statistics.mean(accuracies),
        "accuracy_std": statistics.stdev(accuracies),
        "forgetting_mean": statistics.mean(forgettings),
        "forgetting_std": statistics.stdev(forgettings),
        "lambda_ewc": seed_results[0]["lambda_ewc"] if seed_results else None,
    }


def save_summary_csv(seed_results: List[Dict], summary: Dict, filepath: str) -> None:
    """
    Save results/ewc_summary.csv with one row per seed plus mean/std rows.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "final_average_accuracy", "average_forgetting"])

        for r in seed_results:
            writer.writerow([r["seed"], r["final_average_accuracy"], r["average_forgetting"]])

        writer.writerow(["mean", summary["accuracy_mean"], summary["forgetting_mean"]])
        writer.writerow(["std", summary["accuracy_std"], summary["forgetting_std"]])

    print(f"EWC summary saved to: {filepath}")


def run_ewc_experiment(
    seeds: List[int] = SEEDS,
    lambda_ewc: float = LAMBDA_EWC,
) -> Dict:
    """
    Run the complete three-seed EWC experiment.

    Args:
        seeds: List of seeds to run
        lambda_ewc: EWC regularization strength

    Returns:
        Dict containing seed results and summary statistics
    """
    device = get_device()
    print("=" * 60)
    print("EWC EXPERIMENT (Three-Seed)")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"EWC lambda: {lambda_ewc}\n")

    seed_results = []
    for seed in seeds:
        try:
            result = run_single_seed(seed, device, lambda_ewc=lambda_ewc)
            seed_results.append(result)
        except Exception as exc:
            print(f"\n[FAILED] Seed {seed} raised an exception:")
            traceback.print_exc()
            raise RuntimeError(f"EWC experiment stopped: seed {seed} failed.") from exc

    # Summarize results
    summary = summarize_across_seeds(seed_results)

    print("=" * 60)
    print("EWC THREE-SEED SUMMARY")
    print("=" * 60)
    print(f"EWC lambda: {lambda_ewc}\n")
    print("Final Average Accuracy:")
    print(f"  Mean: {summary['accuracy_mean']:.4f} ({summary['accuracy_mean'] * 100:.2f}%)")
    print(f"  Std:  {summary['accuracy_std']:.4f} ({summary['accuracy_std'] * 100:.2f}%)\n")
    print("Average Forgetting:")
    print(f"  Mean: {summary['forgetting_mean']:.4f} ({summary['forgetting_mean'] * 100:.2f}%)")
    print(f"  Std:  {summary['forgetting_std']:.4f} ({summary['forgetting_std'] * 100:.2f}%)\n")

    # Show comparison to baseline
    print("COMPARISON TO BASELINE (from previous results):")
    print(f"  Baseline final average accuracy: ~19.59%")
    print(f"  EWC final average accuracy:      {summary['accuracy_mean'] * 100:.2f}%")
    print(f"  Baseline average forgetting:     ~79.31%")
    print(f"  EWC average forgetting:          {summary['forgetting_mean'] * 100:.2f}%")

    # Save summary
    summary_path = os.path.join(RESULTS_DIR, "ewc_summary.csv")
    save_summary_csv(seed_results, summary, summary_path)

    return {"seed_results": seed_results, "summary": summary}


if __name__ == "__main__":
    run_ewc_experiment()