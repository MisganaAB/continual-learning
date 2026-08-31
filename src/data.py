"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task 1: Dataset and Task Setup

This module ONLY handles:
    - Loading MNIST
    - Splitting it into 5 sequential class-incremental tasks
    - Providing per-task train/test loaders (with ORIGINAL labels kept, i.e.
      no remapping to 0/1 per task)
    - A reusable seeding function for reproducibility across seeds 42/123/456
    - Sanity-check printing to verify the split is correct

Nothing about the model, training loop, evaluation loop, forgetting metric,
replay, EWC, or plotting is implemented here on purpose -- those belong to
later stages of the project.
"""

import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------
# Fixed by the assignment: 5 tasks, 2 classes each, original MNIST labels kept
# (i.e. Task 2's labels are {2, 3}, NOT remapped to {0, 1}). This is required
# because the final model is class-incremental with a single 10-way head.
TASK_CLASS_SPLITS: List[Tuple[int, int]] = [
    (0, 1),  # Task 1
    (2, 3),  # Task 2
    (4, 5),  # Task 3
    (6, 7),  # Task 4
    (8, 9),  # Task 5
]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """
    Set the random seed for python, numpy, and torch (CPU + CUDA).

    This is a mechanism, not a hard-coded single value, so that later stages
    can loop over the three required seeds (42, 123, 456) and re-call this
    function before each full run.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def get_mnist_datasets(data_root: str = "./data") -> Tuple[Dataset, Dataset]:
    """
    Download (if needed) and load the full MNIST train and test datasets.

    Preprocessing pipeline (standard, appropriate for an MLP):
        1. ToTensor()   -- converts PIL image [0, 255] to float tensor [0, 1]
        2. Normalize()  -- standardizes using MNIST's known global mean/std
                           so pixel values are roughly zero-mean/unit-variance,
                           which helps MLP training converge more reliably.
    We deliberately keep this simple (no augmentation) since data
    augmentation is not part of this assignment's requirements.
    """
    mnist_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),  # standard MNIST mean/std
        ]
    )

    train_dataset = datasets.MNIST(
        root=data_root, train=True, download=True, transform=mnist_transform
    )
    test_dataset = datasets.MNIST(
        root=data_root, train=False, download=True, transform=mnist_transform
    )
    return train_dataset, test_dataset


# ---------------------------------------------------------------------------
# Task splitting
# ---------------------------------------------------------------------------
def _indices_for_classes(dataset: Dataset, classes: Tuple[int, int]) -> List[int]:
    """
    Return the list of indices in `dataset` whose label belongs to `classes`.

    Uses the dataset's `.targets` tensor directly (fast) rather than looping
    with __getitem__, since torchvision's MNIST exposes labels this way.
    """
    targets = dataset.targets  # tensor of shape (N,), original MNIST labels
    mask = (targets == classes[0]) | (targets == classes[1])
    return torch.nonzero(mask, as_tuple=True)[0].tolist()


def build_split_mnist_tasks(
    train_dataset: Dataset, test_dataset: Dataset
) -> List[Dict]:
    """
    Build the 5 Split-MNIST tasks.

    Returns a list of 5 dicts, one per task, each containing:
        - "task_id": 1-indexed task number
        - "classes": tuple of the two original MNIST class labels for this task
        - "train_subset": Subset of train_dataset with only this task's classes
        - "test_subset": Subset of test_dataset with only this task's classes

    IMPORTANT: labels are NOT remapped. A Subset just restricts which
    examples are visible; the labels returned by __getitem__ are still the
    original MNIST labels (e.g. Task 2 yields labels 2 and 3, never 0/1).
    This matches the class-incremental setting where the eventual model has
    one 10-way output head.
    """
    tasks = []
    for task_id, classes in enumerate(TASK_CLASS_SPLITS, start=1):
        train_indices = _indices_for_classes(train_dataset, classes)
        test_indices = _indices_for_classes(test_dataset, classes)

        tasks.append(
            {
                "task_id": task_id,
                "classes": classes,
                "train_subset": Subset(train_dataset, train_indices),
                "test_subset": Subset(test_dataset, test_indices),
            }
        )
    return tasks


# ---------------------------------------------------------------------------
# Loader construction
# ---------------------------------------------------------------------------
def make_task_dataloaders(
    tasks: List[Dict], batch_size: int = 64, seed: int = 42
) -> List[Dict]:
    """
    Attach a train DataLoader and a test DataLoader to each task dict.

    - Training loader: shuffled (standard for training), contains ONLY the
      current task's classes -- no mixing of previous tasks' data, as
      required for the baseline (non-replay) experiment.
    - Test loader: not shuffled, since we only need it for evaluation and
      order doesn't matter there. Kept separate per task so later stages can
      evaluate each task individually to build an accuracy matrix.

    A generator seeded with `seed` is used for the shuffling so that runs
    are reproducible for a given seed value.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)

    for task in tasks:
        task["train_loader"] = DataLoader(
            task["train_subset"],
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )
        task["test_loader"] = DataLoader(
            task["test_subset"],
            batch_size=batch_size,
            shuffle=False,
        )
    return tasks


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
def verify_and_print_task_info(tasks: List[Dict]) -> None:
    """
    Print sanity-check information for each task and assert that each task
    contains ONLY its intended two classes. This is meant to be run once
    after setup to visually + programmatically confirm correctness before
    moving on to later stages of the project.
    """
    print("=" * 70)
    print("SPLIT-MNIST TASK SETUP -- SANITY CHECKS")
    print("=" * 70)

    for task in tasks:
        task_id = task["task_id"]
        expected_classes = set(task["classes"])

        # Collect the actual label values present in the train and test subsets.
        train_labels = _labels_in_subset(task["train_subset"])
        test_labels = _labels_in_subset(task["test_subset"])

        # Hard assertion: fail loudly if anything other than the intended
        # two classes leaked into this task's data.
        assert train_labels == expected_classes, (
            f"Task {task_id} train labels {train_labels} != "
            f"expected {expected_classes}"
        )
        assert test_labels == expected_classes, (
            f"Task {task_id} test labels {test_labels} != "
            f"expected {expected_classes}"
        )

        print(f"\nTask {task_id}: classes {sorted(expected_classes)}")
        print(f"  Train examples : {len(task['train_subset'])}")
        print(f"  Test examples  : {len(task['test_subset'])}")
        print(f"  Labels in train: {sorted(train_labels)}")
        print(f"  Labels in test : {sorted(test_labels)}")

    print("\n" + "=" * 70)
    print("All tasks verified: each contains exactly its intended classes.")
    print("=" * 70)


def _labels_in_subset(subset: Subset) -> set:
    """Return the set of unique original labels present in a Subset."""
    base_targets = subset.dataset.targets
    subset_targets = base_targets[subset.indices]
    return set(subset_targets.tolist())


# ---------------------------------------------------------------------------
# Main: build everything and run sanity checks
# ---------------------------------------------------------------------------
def setup_split_mnist(seed: int = 42, batch_size: int = 64, data_root: str = "./data") -> List[Dict]:
    """
    Convenience function tying the pieces together:
        1. seed everything
        2. load MNIST
        3. build the 5 tasks
        4. attach dataloaders
    Returns the list of task dicts, ready to be consumed by later stages
    (model/training code, which is NOT part of this task).
    """
    set_seed(seed)
    train_dataset, test_dataset = get_mnist_datasets(data_root)
    tasks = build_split_mnist_tasks(train_dataset, test_dataset)
    tasks = make_task_dataloaders(tasks, batch_size=batch_size, seed=seed)
    return tasks


if __name__ == "__main__":
    # Demonstration run with the first required seed. Later stages will
    # loop this whole pipeline over seeds 42, 123, 456.
    demo_tasks = setup_split_mnist(seed=42)
    verify_and_print_task_info(demo_tasks)

    # Quick demonstration that a training batch really only contains the
    # current task's classes (using Task 3 as an example).
    example_task = demo_tasks[2]
    images, labels = next(iter(example_task["train_loader"]))
    print(f"\nExample batch from Task {example_task['task_id']}:")
    print(f"  Batch shape : {tuple(images.shape)}")
    print(f"  Unique labels in this batch: {sorted(set(labels.tolist()))}")