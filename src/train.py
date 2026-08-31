"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task 3: Sequential SGD Baseline

This module ONLY implements the plain sequential-SGD baseline training
procedure. It does NOT implement evaluation, the accuracy matrix, the
forgetting metric, the joint-training upper bound, diagnosis, replay, EWC,
ablation, or plotting -- those belong to later stages of the project.
"""

import copy
from typing import Dict, List

import torch
import torch.nn as nn

from data import set_seed, setup_split_mnist
from model import MLP


# ---------------------------------------------------------------------------
# Fixed baseline hyperparameters (must NOT change between baseline runs or
# later mitigation experiments, per the assignment).
# ---------------------------------------------------------------------------
LEARNING_RATE = 0.01
MOMENTUM = 0.0
BATCH_SIZE = 64
EPOCHS_PER_TASK = 5


def get_device() -> torch.device:
    """Automatically select CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _check_task_labels(task: Dict) -> None:
    """
    Sanity check: confirm the task's training subset contains ONLY its
    intended two classes. This does not alter labels in any way -- it only
    guards against accidental data leakage between tasks.
    """
    expected_classes = set(task["classes"])
    subset = task["train_subset"]
    actual_labels = set(subset.dataset.targets[subset.indices].tolist())
    assert actual_labels == expected_classes, (
        f"Task {task['task_id']} training data contains labels "
        f"{actual_labels}, expected only {expected_classes}."
    )
    print(f"Task {task['task_id']} -> labels {sorted(actual_labels)} (verified)")


def train_one_task(
    model: nn.Module,
    task_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
) -> None:
    """
    Train `model` on a single task's DataLoader for `epochs` epochs.

    This function does NOT evaluate the model and does NOT reset the model
    or optimizer -- both are expected to be shared/reused across tasks by
    the caller, which is exactly what makes this a sequential baseline
    (no protection against catastrophic forgetting).
    """
    model.train()

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        num_batches = 0

        for images, labels in task_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / max(num_batches, 1)
        print(f"Epoch {epoch}/{epochs} - loss: {avg_loss:.4f}")


def train_sequential(seed: int = 42, batch_size: int = BATCH_SIZE, tasks: List[Dict] = None) -> Dict:
    """
    Train ONE MLP sequentially over all five Split-MNIST tasks, using
    plain SGD with no continual-learning mitigation whatsoever.

    Args:
        seed: controls model initialization (and DataLoader shuffling, if
            `tasks` is not supplied and must be built here).
        batch_size: only used if `tasks` is not supplied.
        tasks: optionally, a pre-built list of task dicts (as produced by
            `setup_split_mnist`). Passing the SAME `tasks` object used
            elsewhere (e.g. by evaluate.py) ensures training and evaluation
            share one source of truth for the dataset/loaders, instead of
            silently building two independent copies of Split-MNIST. If
            omitted, `tasks` is built internally exactly as before.

    Returns a dict with:
        - "model": the final model after all 5 tasks (for convenience;
          the checkpoints below are what later stages should actually use)
        - "checkpoints": {task_id: state_dict_copy} after each completed task
        - "seed": the seed used for this run
    """
    # Reproducibility: seed everything (including model init) before the
    # model is constructed, regardless of whether `tasks` was supplied.
    set_seed(seed)

    # Only build the task setup if the caller didn't already provide one.
    # This is what makes it possible for evaluate.py to pass in the exact
    # same `tasks` object it will later evaluate against.
    if tasks is None:
        tasks = setup_split_mnist(seed=seed, batch_size=batch_size)

    device = get_device()
    print(f"Seed: {seed}")
    print(f"Device: {device}\n")

    # ONE model, ONE optimizer, created once and reused across all tasks.
    model = MLP().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    criterion = nn.CrossEntropyLoss()

    checkpoints: Dict[int, Dict[str, torch.Tensor]] = {}

    for task in tasks:
        task_id = task["task_id"]
        print(f"Task {task_id}/{len(tasks)}")

        # Guard against accidental leakage of other tasks' classes.
        _check_task_labels(task)

        # Train the SAME model/optimizer further on this task's data only.
        train_one_task(
            model=model,
            task_loader=task["train_loader"],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epochs=EPOCHS_PER_TASK,
        )

        # Save an independent snapshot of the model's weights right after
        # finishing this task, so later stages (evaluate.py) can reload
        # the model exactly as it stood at this point in the sequence.
        checkpoints[task_id] = copy.deepcopy(model.state_dict())
        print(f"Checkpoint saved for Task {task_id}\n")

    return {"model": model, "checkpoints": checkpoints, "seed": seed}


if __name__ == "__main__":
    # Demo: run ONE sequential baseline experiment with seed 42.
    # Running all three required seeds will be handled by a separate
    # experiment-runner script later.
    result = train_sequential(seed=42)

    print("Training complete.")
    print(f"Checkpoints produced for tasks: {sorted(result['checkpoints'].keys())}")