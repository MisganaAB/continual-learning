"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task 5: Metrics

This module implements the metrics required for the sequential-SGD
baseline:

    1. Final average accuracy
    2. Average forgetting

It does NOT implement training, evaluation, diagnosis, EWC, replay,
ablation, plotting, or experiment orchestration.
"""

import math
from typing import List


def final_average_accuracy(matrix: List[List[float]]) -> float:
    """
    Calculate the final average accuracy across all five tasks.

    The final model is the model after completing Task 5, so we take the
    accuracies in the final row of the accuracy matrix and average them.

    Example:

        R[4] = [0.00, 0.00, 0.00, 0.00, 0.98]

        Final average accuracy = 0.196

    Returns:
        Mean accuracy across all tasks at the final training stage.
    """
    if not matrix:
        raise ValueError("Accuracy matrix cannot be empty.")

    final_row = matrix[-1]

    valid_values = [
        value for value in final_row
        if not math.isnan(value)
    ]

    if len(valid_values) != len(matrix):
        raise ValueError(
            "Final row must contain an accuracy value for every task."
        )

    return sum(valid_values) / len(valid_values)


def average_forgetting(matrix: List[List[float]]) -> float:
    """
    Calculate average forgetting across all tasks.

    For each task j:

        forgetting_j =
            best accuracy achieved on task j
            - final accuracy on task j

    The best accuracy is taken from all stages at which that task had
    already been learned.

    The final accuracy is taken from the final row of the matrix.

    Example:

        Task 1:
            best = 0.9991
            final = 0.0000
            forgetting = 0.9991

    The forgetting values for all five tasks are then averaged.

    Returns:
        Mean forgetting across all tasks.
    """
    if not matrix:
        raise ValueError("Accuracy matrix cannot be empty.")

    num_tasks = len(matrix)

    # Verify the matrix is square.
    for row in matrix:
        if len(row) != num_tasks:
            raise ValueError(
                "Accuracy matrix must be square."
            )

    final_row = matrix[-1]

    forgetting_values = []

    for task_index in range(num_tasks):
        # Collect the accuracies for this task from the stages where the
        # task had already been learned.
        task_accuracies = []

        for stage_index in range(task_index, num_tasks):
            value = matrix[stage_index][task_index]

            if math.isnan(value):
                raise ValueError(
                    f"Unexpected NaN at matrix[{stage_index}][{task_index}]."
                )

            task_accuracies.append(value)

        best_accuracy = max(task_accuracies)
        final_accuracy = final_row[task_index]

        forgetting = best_accuracy - final_accuracy
        forgetting_values.append(forgetting)

    return sum(forgetting_values) / len(forgetting_values)


def calculate_metrics(matrix: List[List[float]]) -> dict:
    """
    Calculate all required metrics from an accuracy matrix.

    Returns:
        Dictionary containing:
            - final_average_accuracy
            - average_forgetting
    """
    return {
        "final_average_accuracy": final_average_accuracy(matrix),
        "average_forgetting": average_forgetting(matrix),
    }


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Test using the seed-42 baseline matrix produced by evaluate.py.
    #
    # This is the matrix from:
    # results/baseline_seed_42.csv
    # ------------------------------------------------------------------

    seed_42_matrix = [
        [0.9991, float("nan"), float("nan"), float("nan"), float("nan")],
        [0.0000, 0.9785, float("nan"), float("nan"), float("nan")],
        [0.0000, 0.0000, 0.9915, float("nan"), float("nan")],
        [0.0000, 0.0000, 0.0000, 0.9955, float("nan")],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.9808],
    ]

    metrics = calculate_metrics(seed_42_matrix)

    print("Seed-42 Baseline Metrics")
    print("-" * 30)

    print(
        f"Final average accuracy: "
        f"{metrics['final_average_accuracy']:.4f} "
        f"({metrics['final_average_accuracy'] * 100:.2f}%)"
    )

    print(
        f"Average forgetting: "
        f"{metrics['average_forgetting']:.4f} "
        f"({metrics['average_forgetting'] * 100:.2f}%)"
    )

    # Expected values using the rounded seed-42 matrix above:
    #
    # Final average accuracy:
    # (0.0000 + 0.0000 + 0.0000 + 0.0000 + 0.9808) / 5
    # = 0.19616
    #
    # Average forgetting:
    # T1 = 0.9991 - 0.0000 = 0.9991
    # T2 = 0.9785 - 0.0000 = 0.9785
    # T3 = 0.9915 - 0.0000 = 0.9915
    # T4 = 0.9955 - 0.0000 = 0.9955
    # T5 = 0.9808 - 0.9808 = 0.0000
    #
    # Average = 0.79292

    expected_accuracy = 0.19616
    expected_forgetting = 0.79292

    assert abs(
        metrics["final_average_accuracy"] - expected_accuracy
    ) < 1e-6, "Final average accuracy test failed."

    assert abs(
        metrics["average_forgetting"] - expected_forgetting
    ) < 1e-6, "Average forgetting test failed."

    print("\nAll metric tests passed.")

