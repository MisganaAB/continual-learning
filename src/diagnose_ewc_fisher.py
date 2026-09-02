"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task: EWC Fisher Diagnostic

This is a READ-ONLY diagnostic script that analyzes the Fisher information
matrices saved by the EWC implementation. It does NOT train the model,
does NOT modify checkpoints, and does NOT change any EWC algorithm behavior.

The script loads existing EWC checkpoints from results/ewc_checkpoints_seed_*.pt
and produces detailed statistics about the Fisher information for each task.

Usage:
    python src/diagnose_ewc_fisher.py
"""

import os
import csv
import statistics
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import torch
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456]
RESULTS_DIR = "results"
CHECKPOINT_PATTERN = "ewc_checkpoints_seed_{seed}.pt"

# Parameter groups
CLASSIFIER_NAMES = ["classifier.weight", "classifier.bias"]
FEATURE_EXTRACTOR_NAMES = [
    "feature_extractor.0.weight",
    "feature_extractor.0.bias",
    "feature_extractor.2.weight",
    "feature_extractor.2.bias",
]
ALL_PARAM_NAMES = FEATURE_EXTRACTOR_NAMES + CLASSIFIER_NAMES


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def load_checkpoint(seed: int) -> Dict[str, Any]:
    """Load EWC checkpoint for a given seed."""
    filepath = os.path.join(RESULTS_DIR, CHECKPOINT_PATTERN.format(seed=seed))
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    data = torch.load(filepath, map_location='cpu')
    return data


def validate_checkpoint(data: Dict[str, Any], seed: int) -> None:
    """Validate that the checkpoint contains all expected keys and data."""
    expected_keys = [
        "checkpoints",
        "fisher_history",
        "parameter_history",
        "history_task_ids",
        "lambda_ewc",
        "seed",
    ]

    missing_keys = [k for k in expected_keys if k not in data]
    if missing_keys:
        raise ValueError(f"Seed {seed}: Missing keys: {missing_keys}")

    # Verify seed matches
    if data["seed"] != seed:
        raise ValueError(f"Seed {seed}: Expected seed {seed}, got {data['seed']}")

    # Verify history_task_ids
    if data["history_task_ids"] != [1, 2, 3, 4, 5]:
        raise ValueError(
            f"Seed {seed}: Expected history_task_ids [1,2,3,4,5], "
            f"got {data['history_task_ids']}"
        )

    # Verify lengths
    if len(data["fisher_history"]) != 5:
        raise ValueError(f"Seed {seed}: Expected 5 Fisher dicts, got {len(data['fisher_history'])}")

    if len(data["parameter_history"]) != 5:
        raise ValueError(f"Seed {seed}: Expected 5 parameter snapshots, got {len(data['parameter_history'])}")

    if len(data["checkpoints"]) != 5:
        raise ValueError(f"Seed {seed}: Expected 5 checkpoints, got {len(data['checkpoints'])}")

    # Verify checkpoint keys
    if sorted(data["checkpoints"].keys()) != [1, 2, 3, 4, 5]:
        raise ValueError(f"Seed {seed}: Checkpoint keys should be 1-5, got {sorted(data['checkpoints'].keys())}")


def is_finite_tensor(t: torch.Tensor) -> bool:
    """Check if a tensor is all finite."""
    return torch.isfinite(t).all().item()


def get_tensor_stats(t: torch.Tensor) -> Dict[str, Any]:
    """Get statistics for a tensor."""
    flat = t.flatten()
    num_elements = flat.numel()
    num_zeros = (flat == 0).sum().item()
    num_nonfinite = (~torch.isfinite(flat)).sum().item()

    # Only compute stats if tensor has elements and is finite
    if num_elements > 0 and num_nonfinite == 0:
        mean_val = flat.mean().item()
        median_val = flat.median().item()
        max_val = flat.max().item()
        min_val = flat.min().item()
    else:
        mean_val = float('nan')
        median_val = float('nan')
        max_val = float('nan')
        min_val = float('nan')

    return {
        "num_elements": num_elements,
        "num_zeros": num_zeros,
        "zero_percentage": (num_zeros / num_elements * 100) if num_elements > 0 else 0.0,
        "num_nonfinite": num_nonfinite,
        "mean": mean_val,
        "median": median_val,
        "max": max_val,
        "min": min_val,
    }


def safe_divide(a: float, b: float) -> Tuple[float, bool]:
    """Safe division with zero detection."""
    if b == 0:
        return float('inf'), True
    return a / b, False


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------
def analyze_fisher_stats(data: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Analyze Fisher statistics for all tasks."""
    fisher_history = data["fisher_history"]
    history_task_ids = data["history_task_ids"]

    results = {
        "seed": seed,
        "lambda": data["lambda_ewc"],
        "tasks": {},
        "task_stats": {},
    }

    for task_idx, task_id in enumerate(history_task_ids):
        fisher_dict = fisher_history[task_idx]
        task_results = {
            "task_id": task_id,
            "parameters": {},
            "total_elements": 0,
            "total_zeros": 0,
            "total_nonfinite": 0,
            "all_values": [],
        }

        for param_name in ALL_PARAM_NAMES:
            if param_name not in fisher_dict:
                print(f"  Warning: {param_name} not found in Fisher dict for Task {task_id}")
                continue

            t = fisher_dict[param_name]
            stats = get_tensor_stats(t)
            task_results["parameters"][param_name] = {
                "shape": tuple(t.shape),
                "stats": stats,
            }
            task_results["total_elements"] += stats["num_elements"]
            task_results["total_zeros"] += stats["num_zeros"]
            task_results["total_nonfinite"] += stats["num_nonfinite"]

            # Collect values for global stats if finite
            if stats["num_nonfinite"] == 0:
                task_results["all_values"].extend(t.flatten().tolist())

        # Compute global stats for this task
        if task_results["all_values"]:
            vals = np.array(task_results["all_values"])
            task_results["global_mean"] = vals.mean()
            task_results["global_median"] = np.median(vals)
            task_results["global_max"] = vals.max()
            task_results["global_min"] = vals.min()
            task_results["global_std"] = vals.std()
        else:
            task_results["global_mean"] = float('nan')
            task_results["global_median"] = float('nan')
            task_results["global_max"] = float('nan')
            task_results["global_min"] = float('nan')
            task_results["global_std"] = float('nan')

        task_results["zero_percentage"] = (
            task_results["total_zeros"] / task_results["total_elements"] * 100
            if task_results["total_elements"] > 0 else 0.0
        )

        results["tasks"][task_id] = task_results

        # Store simplified stats for table
        results["task_stats"][task_id] = {
            "mean": task_results["global_mean"],
            "median": task_results["global_median"],
            "max": task_results["global_max"],
            "zero_percentage": task_results["zero_percentage"],
            "nonfinite": task_results["total_nonfinite"],
        }

    return results


def analyze_parameter_movement(
    data: Dict[str, Any],
    seed: int
) -> Dict[str, Any]:
    """Analyze parameter movement from snapshots to final model."""
    checkpoints = data["checkpoints"]
    parameter_history = data["parameter_history"]
    fisher_history = data["fisher_history"]
    history_task_ids = data["history_task_ids"]

    final_checkpoint = checkpoints[5]
    final_params = {
        name: final_checkpoint[name].clone()
        for name in ALL_PARAM_NAMES
        if name in final_checkpoint
    }

    results = {
        "seed": seed,
        "tasks": {},
        "global": {
            "task_contributions": {},
        }
    }

    for task_idx, task_id in enumerate(history_task_ids):
        snapshot = parameter_history[task_idx]
        fisher = fisher_history[task_idx]

        task_results = {
            "task_id": task_id,
            "parameters": {},
            "total_weighted_movement": 0.0,
            "total_raw_contribution": 0.0,
            "parameter_contributions": {},
        }

        for param_name in ALL_PARAM_NAMES:
            if param_name not in final_params or param_name not in snapshot or param_name not in fisher:
                continue

            final_p = final_params[param_name]
            snap_p = snapshot[param_name]
            fisher_p = fisher[param_name]

            delta = final_p - snap_p
            delta_sq = delta ** 2

            # Movement stats
            abs_delta = delta.abs()
            task_results["parameters"][param_name] = {
                "mean_abs_delta": abs_delta.mean().item(),
                "max_abs_delta": abs_delta.max().item(),
                "l2_norm": delta.norm().item(),
            }

            # Fisher-weighted movement
            weighted = fisher_p * delta_sq
            weighted_sum = weighted.sum().item()
            raw_contribution = 0.5 * weighted_sum

            task_results["total_weighted_movement"] += weighted_sum
            task_results["total_raw_contribution"] += raw_contribution
            task_results["parameter_contributions"][param_name] = raw_contribution

        results["tasks"][task_id] = task_results
        results["global"]["task_contributions"][task_id] = task_results["total_raw_contribution"]

    return results


def analyze_classifier_vs_extractor(
    movement_results: Dict[str, Any],
    data: Dict[str, Any]
) -> Dict[str, Any]:
    """Analyze classifier vs feature extractor contributions."""
    results = {
        "seed": movement_results["seed"],
        "tasks": {},
    }

    for task_id, task_result in movement_results["tasks"].items():
        classifier_contrib = 0.0
        extractor_contrib = 0.0

        for param_name, contrib in task_result["parameter_contributions"].items():
            if param_name in CLASSIFIER_NAMES:
                classifier_contrib += contrib
            elif param_name in FEATURE_EXTRACTOR_NAMES:
                extractor_contrib += contrib

        total = classifier_contrib + extractor_contrib

        results["tasks"][task_id] = {
            "classifier_contrib": classifier_contrib,
            "extractor_contrib": extractor_contrib,
            "total": total,
            "classifier_percentage": (classifier_contrib / total * 100) if total > 0 else 0.0,
            "extractor_percentage": (extractor_contrib / total * 100) if total > 0 else 0.0,
        }

    return results


def compute_fisher_ratios(fisher_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Fisher magnitude ratios across tasks."""
    ratios = {}
    param_ratios = defaultdict(lambda: {})

    task_means = {}
    for task_id, task_result in fisher_stats["tasks"].items():
        task_means[task_id] = task_result["global_mean"]

        # Per-parameter means
        for param_name, param_data in task_result["parameters"].items():
            if param_data["stats"]["num_nonfinite"] == 0:
                param_ratios[param_name][task_id] = param_data["stats"]["mean"]

    # Compute global ratios
    t1_mean = task_means.get(1, float('nan'))
    for task_id in [2, 3, 4, 5]:
        if task_id in task_means and not np.isnan(t1_mean) and t1_mean > 0:
            ratio, zero_denom = safe_divide(task_means[task_id], t1_mean)
            ratios[task_id] = {"ratio": ratio, "zero_denom": zero_denom}
        else:
            ratios[task_id] = {"ratio": float('nan'), "zero_denom": True}

    # Compute per-parameter ratios
    per_param_ratios = {}
    for param_name, task_values in param_ratios.items():
        if 1 not in task_values:
            continue
        t1_val = task_values[1]
        per_param_ratios[param_name] = {}
        for task_id in [2, 3, 4, 5]:
            if task_id in task_values and t1_val > 0:
                ratio, zero_denom = safe_divide(task_values[task_id], t1_val)
                per_param_ratios[param_name][task_id] = {"ratio": ratio, "zero_denom": zero_denom}
            else:
                per_param_ratios[param_name][task_id] = {"ratio": float('nan'), "zero_denom": True}

    return {
        "global_ratios": ratios,
        "per_parameter_ratios": per_param_ratios,
    }


# ---------------------------------------------------------------------------
# Printing functions
# ---------------------------------------------------------------------------
def print_basic_checkpoint_info(data: Dict[str, Any], seed: int) -> None:
    """Print basic checkpoint information."""
    print(f"\n{'='*80}")
    print(f"SEED {seed} - BASIC CHECKPOINT INFO")
    print(f"{'='*80}")
    print(f"Lambda EWC: {data['lambda_ewc']}")
    print(f"History task IDs: {data['history_task_ids']}")
    print(f"Number of Fisher dicts: {len(data['fisher_history'])}")
    print(f"Number of parameter snapshots: {len(data['parameter_history'])}")
    print(f"Number of checkpoints: {len(data['checkpoints'])}")

    # Check finiteness
    all_finite = True
    for task_id in [1, 2, 3, 4, 5]:
        fisher_dict = data['fisher_history'][task_id - 1]
        for param_name, t in fisher_dict.items():
            if not is_finite_tensor(t):
                all_finite = False
                print(f"  WARNING: Task {task_id}, {param_name} has non-finite values")

        snapshot = data['parameter_history'][task_id - 1]
        for param_name, t in snapshot.items():
            if not is_finite_tensor(t):
                all_finite = False
                print(f"  WARNING: Task {task_id}, {param_name} snapshot has non-finite values")

    print(f"All tensors finite: {all_finite}")

    # Print parameter names and shapes
    sample_task = data['fisher_history'][0]
    print("\nParameter names and shapes:")
    for param_name in ALL_PARAM_NAMES:
        if param_name in sample_task:
            print(f"  {param_name}: {tuple(sample_task[param_name].shape)}")


def print_fisher_table(fisher_stats: Dict[str, Any]) -> None:
    """Print Fisher statistics table."""
    seed = fisher_stats["seed"]
    print(f"\n{'='*80}")
    print(f"SEED {seed} - FISHER STATISTICS BY TASK")
    print(f"{'='*80}")

    print(f"\n{'Task':<6} {'Mean':<12} {'Median':<12} {'Max':<12} {'Zero %':<10} {'Nonfinite':<10}")
    print("-" * 70)

    for task_id in [1, 2, 3, 4, 5]:
        stats = fisher_stats["task_stats"][task_id]
        mean_str = f"{stats['mean']:.6e}" if not np.isnan(stats['mean']) else "nan"
        median_str = f"{stats['median']:.6e}" if not np.isnan(stats['median']) else "nan"
        max_str = f"{stats['max']:.6e}" if not np.isnan(stats['max']) else "nan"
        zero_str = f"{stats['zero_percentage']:.2f}" if not np.isnan(stats['zero_percentage']) else "nan"

        print(f"T{task_id:<5} {mean_str:<12} {median_str:<12} {max_str:<12} {zero_str:<10} {stats['nonfinite']:<10}")


def print_per_parameter_fisher(fisher_stats: Dict[str, Any]) -> None:
    """Print per-parameter Fisher statistics."""
    seed = fisher_stats["seed"]
    print(f"\n{'='*80}")
    print(f"SEED {seed} - PER-PARAMETER FISHER STATISTICS")
    print(f"{'='*80}")

    for task_id in [1, 2, 3, 4, 5]:
        task_result = fisher_stats["tasks"][task_id]
        print(f"\nTask {task_id}")
        print("-" * 80)
        print(f"{'Parameter':<35} {'Mean':<12} {'Median':<12} {'Max':<12} {'Zero %':<10}")
        print("-" * 80)

        for param_name in ALL_PARAM_NAMES:
            if param_name not in task_result["parameters"]:
                continue

            stats = task_result["parameters"][param_name]["stats"]
            mean_str = f"{stats['mean']:.6e}" if not np.isnan(stats['mean']) else "nan"
            median_str = f"{stats['median']:.6e}" if not np.isnan(stats['median']) else "nan"
            max_str = f"{stats['max']:.6e}" if not np.isnan(stats['max']) else "nan"
            zero_str = f"{stats['zero_percentage']:.2f}"

            print(f"{param_name:<35} {mean_str:<12} {median_str:<12} {max_str:<12} {zero_str:<10}")


def print_fisher_ratios(ratios: Dict[str, Any], seed: int) -> None:
    """Print Fisher ratio analysis."""
    print(f"\n{'='*80}")
    print(f"SEED {seed} - FISHER MAGNITUDE RATIOS (relative to Task 1)")
    print(f"{'='*80}")

    print("\nGlobal ratios:")
    for task_id, ratio_data in ratios["global_ratios"].items():
        if ratio_data["zero_denom"]:
            print(f"  T{task_id}/T1: division by zero (T1 mean = 0)")
        else:
            print(f"  T{task_id}/T1: {ratio_data['ratio']:.6e}")

    print("\nPer-parameter ratios (selected):")
    for param_name in ALL_PARAM_NAMES:
        if param_name in ratios["per_parameter_ratios"]:
            param_ratios = ratios["per_parameter_ratios"][param_name]
            print(f"\n  {param_name}:")
            for task_id in [2, 3, 4, 5]:
                if task_id in param_ratios:
                    r = param_ratios[task_id]
                    if r["zero_denom"]:
                        print(f"    T{task_id}/T1: division by zero")
                    else:
                        print(f"    T{task_id}/T1: {r['ratio']:.6e}")


def print_parameter_movement(movement: Dict[str, Any], lambda_ewc: float) -> None:
    """Print parameter movement analysis."""
    seed = movement["seed"]
    print(f"\n{'='*80}")
    print(f"SEED {seed} - PARAMETER MOVEMENT ANALYSIS")
    print(f"{'='*80}")

    print("\nMovement from snapshots to final model (Task 5):")
    for task_id in [1, 2, 3, 4, 5]:
        task_result = movement["tasks"][task_id]
        print(f"\nTask {task_id}:")
        print(f"  Total weighted movement (sum F * delta^2): {task_result['total_weighted_movement']:.6e}")
        print(f"  Total raw EWC contribution: {task_result['total_raw_contribution']:.6e}")
        print(f"  Lambda-weighted contribution: {task_result['total_raw_contribution'] * lambda_ewc:.6e}")

        print("  Per-parameter:")
        for param_name in ALL_PARAM_NAMES:
            if param_name in task_result["parameters"]:
                p = task_result["parameters"][param_name]
                contrib = task_result["parameter_contributions"].get(param_name, 0.0)
                print(f"    {param_name}:")
                print(f"      mean |delta|: {p['mean_abs_delta']:.6e}")
                print(f"      max |delta|: {p['max_abs_delta']:.6e}")
                print(f"      L2 norm: {p['l2_norm']:.6e}")
                print(f"      raw contribution: {contrib:.6e}")


def print_ewc_contributions(movement: Dict[str, Any], lambda_ewc: float) -> None:
    """Print EWC contribution decomposition."""
    seed = movement["seed"]
    print(f"\n{'='*80}")
    print(f"SEED {seed} - EWC CONTRIBUTION DECOMPOSITION")
    print(f"{'='*80}")

    total_raw = sum(movement["global"]["task_contributions"].values())
    lambda_weighted = total_raw * lambda_ewc

    print(f"\nFinal model EWC contributions (raw, no lambda):")
    for task_id in [1, 2, 3, 4, 5]:
        contrib = movement["global"]["task_contributions"][task_id]
        print(f"  Task {task_id}: {contrib:.6e}")

    print(f"\nTotal raw EWC: {total_raw:.6e}")
    print(f"Lambda ({lambda_ewc}) * total: {lambda_weighted:.6e}")


def print_classifier_extractor_analysis(classifier_extractor: Dict[str, Any]) -> None:
    """Print classifier vs feature extractor analysis."""
    seed = classifier_extractor["seed"]
    print(f"\n{'='*80}")
    print(f"SEED {seed} - CLASSIFIER VS FEATURE EXTRACTOR CONTRIBUTIONS")
    print(f"{'='*80}")

    for task_id in [1, 2, 3, 4, 5]:
        result = classifier_extractor["tasks"][task_id]
        print(f"\nTask {task_id}:")
        print(f"  Classifier contribution: {result['classifier_contrib']:.6e}")
        print(f"  Feature extractor contribution: {result['extractor_contrib']:.6e}")
        print(f"  Classifier %: {result['classifier_percentage']:.2f}%")
        print(f"  Feature extractor %: {result['extractor_percentage']:.2f}%")


def print_aggregate_summary(all_results: List[Dict[str, Any]]) -> None:
    """Print aggregate summary across all seeds."""
    print(f"\n{'='*80}")
    print("AGGREGATE SUMMARY ACROSS ALL SEEDS")
    print(f"{'='*80}")

    # Collect per-task stats
    task_stats = defaultdict(lambda: {"means": [], "maxes": [], "contribs": []})
    classifier_percentages = defaultdict(list)

    for result in all_results:
        fisher_stats = result["fisher_stats"]
        movement = result["movement"]
        classifier_extractor = result["classifier_extractor"]

        for task_id in [1, 2, 3, 4, 5]:
            stats = fisher_stats["task_stats"][task_id]
            if not np.isnan(stats["mean"]):
                task_stats[task_id]["means"].append(stats["mean"])
            if not np.isnan(stats["max"]):
                task_stats[task_id]["maxes"].append(stats["max"])

            contrib = movement["global"]["task_contributions"][task_id]
            task_stats[task_id]["contribs"].append(contrib)

            cp = classifier_extractor["tasks"][task_id]["classifier_percentage"]
            classifier_percentages[task_id].append(cp)

    print("\nFisher Statistics (mean across seeds):")
    print(f"{'Task':<6} {'Mean Fisher':<14} {'Std Fisher':<14} {'Mean Max':<14} {'Std Max':<14}")
    print("-" * 70)

    for task_id in [1, 2, 3, 4, 5]:
        stats = task_stats[task_id]
        if stats["means"]:
            mean_val = np.mean(stats["means"])
            std_val = np.std(stats["means"])
            mean_max = np.mean(stats["maxes"])
            std_max = np.std(stats["maxes"])
            print(f"T{task_id:<5} {mean_val:.6e}    {std_val:.6e}    {mean_max:.6e}    {std_max:.6e}")
        else:
            print(f"T{task_id:<5} nan             nan             nan             nan")

    print("\nEWC Contributions at final model (mean across seeds):")
    print(f"{'Task':<6} {'Mean Contrib':<14} {'Std Contrib':<14} {'Mean Classifier %':<18}")
    print("-" * 70)

    for task_id in [1, 2, 3, 4, 5]:
        stats = task_stats[task_id]
        if stats["contribs"]:
            mean_contrib = np.mean(stats["contribs"])
            std_contrib = np.std(stats["contribs"])
            mean_cp = np.mean(classifier_percentages[task_id])
            print(f"T{task_id:<5} {mean_contrib:.6e}    {std_contrib:.6e}    {mean_cp:.2f}%")
        else:
            print(f"T{task_id:<5} nan             nan             nan")


def print_interpretation(all_results: List[Dict[str, Any]]) -> None:
    """Print interpretation based on measurements."""
    print(f"\n{'='*80}")
    print("DIAGNOSTIC INTERPRETATION")
    print(f"{'='*80}")

    # Aggregate key metrics
    all_classifier_percentages = []
    all_task1_contribs = []
    all_later_contribs = []
    all_fisher_ratios = []

    for result in all_results:
        classifier_extractor = result["classifier_extractor"]
        movement = result["movement"]
        fisher_stats = result["fisher_stats"]

        # Classifier percentages
        for task_id in [1, 2, 3, 4, 5]:
            cp = classifier_extractor["tasks"][task_id]["classifier_percentage"]
            all_classifier_percentages.append(cp)

        # Task 1 contribution vs later tasks
        task1_contrib = movement["global"]["task_contributions"][1]
        all_task1_contribs.append(task1_contrib)

        later_contrib = sum(movement["global"]["task_contributions"][t] for t in [2, 3, 4, 5])
        all_later_contribs.append(later_contrib)

        # Fisher ratios T2/T1
        ratios = fisher_stats["fisher_ratios"]["global_ratios"]
        if 2 in ratios and not ratios[2]["zero_denom"]:
            all_fisher_ratios.append(ratios[2]["ratio"])

    print("\nOBSERVED EVIDENCE:")
    print("-" * 50)

    # 1. Classifier concentration
    avg_classifier_pct = np.mean(all_classifier_percentages) if all_classifier_percentages else float('nan')
    print(f"1. Average classifier contribution: {avg_classifier_pct:.2f}% of total EWC penalty")
    if avg_classifier_pct > 80:
        print("   → Fisher-weighted displacement is HEAVILY concentrated in the classifier")
    elif avg_classifier_pct > 50:
        print("   → Fisher-weighted displacement is moderately concentrated in the classifier")
    else:
        print("   → Fisher-weighted displacement is distributed between classifier and feature extractor")

    # 2. Task 1 vs later tasks
    avg_task1_contrib = np.mean(all_task1_contribs) if all_task1_contribs else float('nan')
    avg_later_contrib = np.mean(all_later_contribs) if all_later_contribs else float('nan')

    if avg_task1_contrib > 0:
        ratio = avg_later_contrib / avg_task1_contrib if avg_task1_contrib > 0 else float('inf')
        print(f"2. Task 1 contribution: {avg_task1_contrib:.6e}")
        print(f"   Later tasks (2-5) contribution: {avg_later_contrib:.6e}")
        print(f"   Later/Task1 ratio: {ratio:.2f}")
        if ratio > 2:
            print("   → Task 1 has a substantially smaller Fisher-weighted parameter displacement than later tasks")
        elif ratio > 1.2:
            print("   → Task 1 has a moderately smaller Fisher-weighted parameter displacement than later tasks")
        else:
            print("   → Task 1 and later tasks have similar Fisher-weighted parameter displacement")
    else:
        print("2. Task 1 contribution is near zero or zero")

    # 3. Fisher ratios
    avg_fisher_ratio = np.mean(all_fisher_ratios) if all_fisher_ratios else float('nan')
    print(f"3. Average T2/T1 Fisher ratio: {avg_fisher_ratio:.2f}" if not np.isnan(avg_fisher_ratio) else "3. T2/T1 Fisher ratio: N/A (division by zero)")
    if avg_fisher_ratio > 2:
        print("   → Later task Fisher magnitudes are MUCH larger than Task 1")
    elif avg_fisher_ratio > 1.2:
        print("   → Later task Fisher magnitudes are moderately larger than Task 1")

    # 4. Feature extractor share
    avg_extractor_pct = 100 - avg_classifier_pct
    print(f"4. Feature extractor accounts for only {avg_extractor_pct:.2f}% of the final EWC penalty")
    if avg_extractor_pct < 20:
        print("   → Fisher-weighted displacement in the feature extractor is VERY small")
    elif avg_extractor_pct < 40:
        print("   → Fisher-weighted displacement in the feature extractor is small")

    print("\nREASONABLE INFERENCES:")
    print("-" * 50)

    if avg_classifier_pct > 80 and avg_extractor_pct < 20:
        print("• The final EWC penalty is concentrated more heavily in the classifier")
        print("  parameters than in the feature extractor parameters. This describes where")
        print("  the measured Fisher-weighted displacement occurs at the final model, not a")
        print("  direct causal measurement of how effectively EWC protected each parameter")
        print("  group.")
    else:
        print("• The final EWC penalty is spread across both classifier and feature")
        print("  extractor parameters, rather than being concentrated in one group.")

    if avg_task1_contrib > 0:
        if avg_later_contrib / avg_task1_contrib > 2:
            print("• Task 1 shows a substantially smaller Fisher-weighted parameter")
            print("  displacement than later tasks. This is a description of the measured")
            print("  displacement, not a direct measurement of forgetting or of how well")
            print("  Task 1 was protected.")
        else:
            print("• All tasks show comparable Fisher-weighted parameter displacement")

    if avg_fisher_ratio > 2:
        print("• Later tasks have MUCH larger Fisher magnitudes, which causes the EWC")
        print("  penalty to be dominated by recent tasks' Fisher-weighted displacement.")
        print("  This does not by itself establish that earlier task knowledge was")
        print("  poorly retained.")

    print("\nLIMITATIONS OF THIS DIAGNOSTIC:")
    print("-" * 50)
    print("• This diagnostic only measures Fisher-weighted parameter displacement")
    print("  (the EWC penalty magnitude), not forgetting itself and not protection")
    print("  effectiveness")
    print("• EWC contribution magnitude does not directly measure forgetting")
    print("• A small contribution can result from small Fisher values, small parameter")
    print("  movement, or both — the two factors are not distinguished by this metric")
    print("  alone")
    print("• A large contribution indicates substantial Fisher-weighted displacement,")
    print("  but does not by itself establish that a parameter group was better or")
    print("  worse protected")
    print("• Fisher information is estimated from training data and may not")
    print("  perfectly reflect parameter importance")
    print("• The diagnostic cannot establish causality between Fisher magnitude and")
    print("  forgetting; other factors (optimizer dynamics, task similarity) also")
    print("  affect forgetting")
    print("• We cannot directly measure whether the feature extractor has")
    print("  drifted based on Fisher alone")


# ---------------------------------------------------------------------------
# CSV saving functions
# ---------------------------------------------------------------------------
def save_summary_csv(all_results: List[Dict[str, Any]]) -> None:
    """Save aggregate summary to CSV."""
    filepath = os.path.join(RESULTS_DIR, "ewc_fisher_diagnostic_summary.csv")

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "task", "fisher_mean", "fisher_max", "raw_contribution", "classifier_percentage"])

        for result in all_results:
            seed = result["seed"]
            fisher_stats = result["fisher_stats"]
            movement = result["movement"]
            classifier_extractor = result["classifier_extractor"]

            for task_id in [1, 2, 3, 4, 5]:
                mean = fisher_stats["task_stats"][task_id]["mean"]
                max_val = fisher_stats["task_stats"][task_id]["max"]
                contrib = movement["global"]["task_contributions"][task_id]
                cp = classifier_extractor["tasks"][task_id]["classifier_percentage"]
                writer.writerow([seed, task_id, mean, max_val, contrib, cp])

    print(f"\nSummary CSV saved to: {filepath}")


def save_contributions_csv(all_results: List[Dict[str, Any]]) -> None:
    """Save per-parameter contribution breakdown to CSV."""
    filepath = os.path.join(RESULTS_DIR, "ewc_fisher_diagnostic_contributions.csv")

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "task", "parameter", "raw_contribution"])

        for result in all_results:
            seed = result["seed"]
            movement = result["movement"]

            for task_id in [1, 2, 3, 4, 5]:
                task_result = movement["tasks"][task_id]
                for param_name, contrib in task_result["parameter_contributions"].items():
                    writer.writerow([seed, task_id, param_name, contrib])

    print(f"Contributions CSV saved to: {filepath}")


# ---------------------------------------------------------------------------
# Main diagnostic function
# ---------------------------------------------------------------------------
def run_diagnostic() -> None:
    """Run the complete EWC Fisher diagnostic across all seeds."""
    print("\n" + "=" * 80)
    print("EWC FISHER DIAGNOSTIC")
    print("=" * 80)
    print("READ-ONLY MODE: Loading saved checkpoints, no training or modification")
    print("=" * 80 + "\n")

    all_results = []

    for seed in SEEDS:
        print(f"\nProcessing seed {seed}...")

        # Load and validate
        data = load_checkpoint(seed)
        validate_checkpoint(data, seed)
        lambda_ewc = data["lambda_ewc"]

        # Run analyses
        fisher_stats = analyze_fisher_stats(data, seed)
        fisher_ratios = compute_fisher_ratios(fisher_stats)
        fisher_stats["fisher_ratios"] = fisher_ratios

        movement = analyze_parameter_movement(data, seed)
        classifier_extractor = analyze_classifier_vs_extractor(movement, data)

        # Print results
        print_basic_checkpoint_info(data, seed)
        print_fisher_table(fisher_stats)
        print_per_parameter_fisher(fisher_stats)
        print_fisher_ratios(fisher_ratios, seed)
        print_parameter_movement(movement, lambda_ewc)
        print_ewc_contributions(movement, lambda_ewc)
        print_classifier_extractor_analysis(classifier_extractor)

        # Store results for aggregate analysis
        all_results.append({
            "seed": seed,
            "lambda_ewc": lambda_ewc,
            "fisher_stats": fisher_stats,
            "movement": movement,
            "classifier_extractor": classifier_extractor,
        })

    if all_results:
        print_aggregate_summary(all_results)
        print_interpretation(all_results)
        save_summary_csv(all_results)
        save_contributions_csv(all_results)
    else:
        print("\nNo seeds were successfully processed; skipping aggregate analysis.")


if __name__ == "__main__":
    run_diagnostic()