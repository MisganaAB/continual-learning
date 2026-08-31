"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task 4: Evaluation and Accuracy Matrix

This module ONLY implements:
    - single-task evaluation using the full 10-class classifier
    - construction of the lower-triangular accuracy matrix R
    - saving R to CSV

It does NOT implement metrics.py (average accuracy, forgetting), the
joint-training upper bound, diagnosis, EWC, replay, ablation, or plotting --
those belong to later stages of the project.
"""

import csv
import math
import os
from typing import Dict, List

import torch
import torch.nn as nn

from data import setup_split_mnist
from model import MLP
from train import train_sequential


def get_device() -> torch.device:
    """Automatically select CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Single-task evaluation
# ---------------------------------------------------------------------------
def evaluate_task(model: nn.Module, test_loader: torch.utils.data.DataLoader, device: torch.device) -> float:
    """
    Evaluate `model` on a single task's COMPLETE test set.

    CRITICAL class-incremental rule: the model is never told which task it
    is looking at. We always take argmax over ALL 10 output logits and
    compare directly against the original MNIST label (which stays 0-9,
    never remapped). We never slice the logits down to the two classes
    that belong to this task -- doing so would silently turn this into an
    (invalid) 2-class evaluation and would hide catastrophic forgetting
    onto other classes' logits.

    Returns:
        accuracy as a float in [0, 1] (correct / total), NOT a percentage.
    """
    model.eval()  # disable dropout/batchnorm-style behavior (none here, but
                  # this is the correct standard practice)
    correct = 0
    total = 0

    with torch.no_grad():  # no gradients needed / weights must not change
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)  # shape: [batch_size, 10]

            # Sanity check: the classifier must always expose all 10 classes.
            assert logits.shape[1] == 10, (
                f"Expected 10 output logits, got {logits.shape[1]}. "
                "Evaluation must always use the full 10-class head."
            )

            # argmax over ALL 10 logits -- no restriction to this task's
            # two classes, and no remapping of labels.
            predictions = torch.argmax(logits, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


# ---------------------------------------------------------------------------
# Accuracy matrix construction
# ---------------------------------------------------------------------------
def build_accuracy_matrix(
    checkpoints: Dict[int, Dict[str, torch.Tensor]],
    tasks: List[Dict],
    device: torch.device,
) -> List[List[float]]:
    """
    Build the lower-triangular accuracy matrix R, where:

        R[i][j] = accuracy on task (j+1)'s test set, using the model
                  checkpoint saved right after finishing task (i+1).

    (0-indexed internally; task numbering in checkpoints/tasks is 1-indexed.)

    Entries where j > i (i.e. the test task had not been learned yet at
    that point in training) are left as float('nan'), since it would be
    meaningless to claim we "evaluated" a task the model has never seen.

    Each checkpoint is loaded into a fresh model instance so that loading
    one checkpoint can never contaminate another, and evaluation never
    mutates any checkpoint's weights (evaluate_task uses torch.no_grad()
    and model.eval()).
    """
    num_tasks = len(tasks)
    # Initialize the full matrix with NaN; only the lower triangle
    # (including the diagonal) will be filled in.
    matrix = [[float("nan")] * num_tasks for _ in range(num_tasks)]

    for i in range(num_tasks):  # i = stage index (0 -> after Task 1, etc.)
        stage_task_id = i + 1

        # Load this stage's checkpoint into a fresh model -- we do NOT
        # retrain or otherwise touch the weights during evaluation.
        model = MLP().to(device)
        model.load_state_dict(checkpoints[stage_task_id])

        for j in range(i + 1):  # only tasks learned so far (j <= i)
            test_task_id = j + 1
            test_loader = tasks[j]["test_loader"]

            # Sanity check: this task's test set must contain only its own
            # two expected classes (guards against data-setup mistakes
            # leaking here from data.py).
            expected_classes = set(tasks[j]["classes"])
            subset = tasks[j]["test_subset"]
            actual_classes = set(subset.dataset.targets[subset.indices].tolist())
            assert actual_classes == expected_classes, (
                f"Task {test_task_id} test set contains {actual_classes}, "
                f"expected only {expected_classes}."
            )

            accuracy = evaluate_task(model, test_loader, device)
            matrix[i][j] = accuracy

    return matrix


# ---------------------------------------------------------------------------
# Sanity checks + pretty printing
# ---------------------------------------------------------------------------
def verify_accuracy_matrix(matrix: List[List[float]]) -> None:
    """
    Verify structural properties of the accuracy matrix:
        1. Shape is (5, 5).
        2. Entries strictly above the diagonal are NaN (task not yet learned).
        3. Entries on/below the diagonal are real numbers in [0, 1].
    """
    num_tasks = len(matrix)
    assert num_tasks == 5, f"Expected 5 rows, got {num_tasks}"
    for row in matrix:
        assert len(row) == 5, f"Expected 5 columns, got {len(row)}"

    for i in range(num_tasks):
        for j in range(num_tasks):
            value = matrix[i][j]
            if j > i:
                assert math.isnan(value), (
                    f"R[{i}][{j}] should be NaN (task {j+1} not yet learned "
                    f"at stage {i+1}), but got {value}."
                )
            else:
                assert not math.isnan(value), f"R[{i}][{j}] should be a real accuracy value."
                assert 0.0 <= value <= 1.0, f"R[{i}][{j}] = {value} is out of [0, 1] range."

    print("Accuracy matrix shape and NaN-pattern verified: (5, 5), lower-triangular.")


def print_accuracy_matrix(matrix: List[List[float]]) -> None:
    """Print a readable, aligned view of the accuracy matrix."""
    num_tasks = len(matrix)
    header = "             " + "".join(f"T{j+1:<8}" for j in range(num_tasks))
    print("\nAccuracy Matrix R\n")
    print(header)

    for i, row in enumerate(matrix):
        cells = []
        for value in row:
            cells.append("-       " if math.isnan(value) else f"{value:<8.4f}")
        print(f"After T{i+1}    " + "".join(cells))


# ---------------------------------------------------------------------------
# CSV saving
# ---------------------------------------------------------------------------
def save_accuracy_matrix_csv(matrix: List[List[float]], filepath: str) -> None:
    """
    Save the accuracy matrix to CSV with columns:
        stage, task_1, task_2, task_3, task_4, task_5

    - "stage" is 1-indexed (stage N = model right after finishing Task N).
    - Missing entries (task not yet learned at that stage) are written as
      empty cells, matching the assignment's example CSV format.
    - Values are floats in [0, 1], NOT percentages.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    num_tasks = len(matrix)

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["stage"] + [f"task_{j+1}" for j in range(num_tasks)]
        writer.writerow(header)

        for i, row in enumerate(matrix):
            csv_row = [i + 1]
            for value in row:
                csv_row.append("" if math.isnan(value) else f"{value:.4f}")
            writer.writerow(csv_row)

    print(f"Accuracy matrix saved to: {filepath}")


if __name__ == "__main__":
    # Demo: one baseline run with seed 42, evaluated into an accuracy matrix.
    device = get_device()
    seed = 42

    # Single source of truth: build the Split-MNIST tasks ONCE here, then
    # hand the exact same `tasks` object to both training and evaluation.
    # This guarantees the model is trained and evaluated against the same
    # train/test subsets and loaders -- no second, independent copy of the
    # dataset is created anywhere in this demo.
    tasks = setup_split_mnist(seed=seed)

    # Run the sequential baseline training from train.py, reusing `tasks`
    # instead of letting train_sequential build its own copy.
    training_result = train_sequential(seed=seed, tasks=tasks)
    checkpoints = training_result["checkpoints"]

    # Build, verify, and print the accuracy matrix.
    accuracy_matrix = build_accuracy_matrix(checkpoints, tasks, device)
    verify_accuracy_matrix(accuracy_matrix)
    print_accuracy_matrix(accuracy_matrix)

    # Save to CSV under results/.
    save_accuracy_matrix_csv(accuracy_matrix, f"results/baseline_seed_{seed}.csv")