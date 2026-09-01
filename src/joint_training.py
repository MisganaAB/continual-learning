"""
This module trains the SAME MLP architecture on ALL TEN MNIST classes at
once (no task boundaries), as a reference point against which the
sequential-SGD baseline's forgetting can be judged. It reuses the existing
`MLP` (model.py) and `setup_split_mnist` / `set_seed` (data.py) exactly as
they are -- model.py, train.py, evaluate.py, metrics.py, and
run_baseline.py are NOT modified.

This is a REFERENCE / UPPER-BOUND result, not a guaranteed theoretical
maximum -- it simply shows what the same architecture and optimizer can
achieve when catastrophic forgetting is not a factor at all.
"""

import csv
import os
import statistics
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from data import set_seed, setup_split_mnist
from model import MLP


# ---------------------------------------------------------------------------
# Fixed configuration -- kept IDENTICAL to the sequential baseline's
# optimizer settings, per the assignment's fairness requirement.
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456]
LEARNING_RATE = 0.01
MOMENTUM = 0.0
BATCH_SIZE = 64

# The sequential baseline trains 5 tasks x 5 epochs/task = 25 task-epochs
# total. For a fair upper-bound comparison, the joint model is trained for
# the SAME total number of epochs (25), but over the full 10-class dataset
# every epoch instead of 5 separate 2-class stages. This keeps "amount of
# training" comparable between the two experiments while removing the
# task-boundary structure that causes forgetting.
TOTAL_EPOCHS = 25

RESULTS_DIR = "results"


def get_device() -> torch.device:
    """Automatically select CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Joint dataset construction
# ---------------------------------------------------------------------------
def _labels_in_subset(subset) -> set:
    """Return the set of unique original labels present in a Subset."""
    targets = subset.dataset.targets
    return set(targets[subset.indices].tolist())


def build_joint_dataloaders(
    tasks: List[Dict], batch_size: int = BATCH_SIZE, seed: int = 42
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Combine the five per-task train subsets (from setup_split_mnist) into
    ONE joint training dataset spanning all ten classes, and likewise
    combine the five per-task test subsets into one joint test dataset
    (which, together, is equivalent to the full MNIST test set).

    There are no task boundaries in the resulting loaders: every batch can
    contain a mix of any of the ten classes, unlike the sequential
    baseline where each task's loader only ever contains two classes.
    """
    train_subsets = [task["train_subset"] for task in tasks]
    test_subsets = [task["test_subset"] for task in tasks]

    joint_train_dataset = ConcatDataset(train_subsets)
    joint_test_dataset = ConcatDataset(test_subsets)

    # Explicit generator (not the global RNG) for shuffling, matching the
    # convention already used in data.py -- keeps model initialization
    # reproducible regardless of how the loader shuffles.
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        joint_train_dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    test_loader = DataLoader(joint_test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, len(joint_train_dataset)


def verify_joint_dataset(tasks: List[Dict], num_train_samples: int) -> None:
    """
    Fairness check: the joint training dataset must contain ALL TEN
    labels 0-9 -- computed directly from each task's train subset targets,
    not assumed from the construction logic. Fails loudly if any class is
    missing (e.g. from an accidental subsetting bug upstream).
    """
    all_train_labels = set()
    for task in tasks:
        all_train_labels |= _labels_in_subset(task["train_subset"])

    expected = set(range(10))
    assert all_train_labels == expected, (
        f"Joint training data must contain all labels {expected}, "
        f"found {all_train_labels}."
    )

    print(f"Joint training samples: {num_train_samples}")
    print(f"Labels present in joint training data: {sorted(all_train_labels)}")


# ---------------------------------------------------------------------------
# Fairness / sanity checks against the assignment's explicit requirements
# ---------------------------------------------------------------------------
def verify_experiment_config(model: nn.Module, optimizer: torch.optim.Optimizer, seeds: List[int], device: torch.device) -> None:
    """
    Verify the joint-training setup matches the assignment's fairness
    requirements exactly. Raises AssertionError immediately on any
    mismatch rather than silently continuing.
    """
    # 1 & 10: the model must expose exactly 10 output logits.
    dummy_input = torch.zeros(1, 1, 28, 28).to(device)
    dummy_output = model(dummy_input)
    assert dummy_output.shape[1] == 10, (
        f"Model must output exactly 10 classes, got {dummy_output.shape[1]}."
    )

    # 3: same MLP architecture as the rest of the project.
    assert isinstance(model, MLP), "Must use the shared MLP from model.py."

    # 4, 5, 6: plain SGD, lr=0.01, momentum=0.
    assert isinstance(optimizer, torch.optim.SGD), "Optimizer must be plain SGD."
    param_group = optimizer.param_groups[0]
    assert param_group["lr"] == LEARNING_RATE, f"Learning rate must be {LEARNING_RATE}."
    assert param_group["momentum"] == MOMENTUM, f"Momentum must be {MOMENTUM}."

    # 7: batch size.
    assert BATCH_SIZE == 64, "Batch size must be 64."

    # 8: total epochs.
    assert TOTAL_EPOCHS == 25, "Total training epochs must be 25 (5 tasks x 5 epochs)."

    # 9: exactly three seeds.
    assert len(seeds) == 3, "Exactly three seeds are required."


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def train_joint(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
) -> None:
    """
    Train `model` on the joint (all-10-class) training loader for `epochs`
    epochs. No task boundaries exist here -- every batch is drawn from the
    full ten-class distribution, unlike the sequential baseline.
    """
    model.train()

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        num_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / max(num_batches, 1)
        # Print every 5th epoch (plus the first) to keep output readable
        # across 25 epochs x 3 seeds, matching the baseline's concise style.
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch}/{epochs} - loss: {avg_loss:.4f}")


def evaluate_joint(model: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    """
    Evaluate `model` on the complete joint (all-10-class) test set, using
    argmax over ALL 10 logits -- the same full 10-class evaluation
    discipline used in evaluate.py's evaluate_task(). No forgetting metric
    is computed here: there is no sequential task progression in this
    experiment, so "forgetting" is not a meaningful quantity for it.
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)

            assert logits.shape[1] == 10, (
                f"Expected 10 output logits, got {logits.shape[1]}."
            )

            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


# ---------------------------------------------------------------------------
# CSV saving
# ---------------------------------------------------------------------------
def save_seed_csv(seed: int, accuracy: float, filepath: str) -> None:
    """Save one seed's joint-training accuracy to its own CSV file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "accuracy"])
        writer.writerow([seed, accuracy])
    print(f"Saved: {filepath}")


def save_summary_csv(seed_results: List[Dict], summary: Dict, filepath: str) -> None:
    """
    Save results/joint_summary.csv with one row per seed plus a "mean" row
    and a "std" row, using full (unrounded) precision values -- same
    convention as run_baseline.py's summary CSV.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "accuracy"])

        for r in seed_results:
            writer.writerow([r["seed"], r["accuracy"]])

        writer.writerow(["mean", summary["mean"]])
        writer.writerow(["std", summary["std"]])

    print(f"Summary saved to: {filepath}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_single_seed(seed: int, device: torch.device) -> Dict:
    """
    Run the joint-training experiment for ONE seed:
        setup_split_mnist(seed) -> combine into joint loaders
            -> verify all 10 classes present
            -> train ONE MLP for 25 epochs over the full dataset
            -> evaluate on the full 10-class test set
            -> save this seed's CSV
    """
    print("=" * 60)
    print(f"Joint training -- seed {seed}")
    print("=" * 60)

    # Seed controls both dataset construction (inside setup_split_mnist)
    # and model initialization below, mirroring train.py's pattern.
    set_seed(seed)
    tasks = setup_split_mnist(seed=seed, batch_size=BATCH_SIZE)

    train_loader, test_loader, num_train_samples = build_joint_dataloaders(
        tasks, batch_size=BATCH_SIZE, seed=seed
    )
    verify_joint_dataset(tasks, num_train_samples)

    model = MLP().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    criterion = nn.CrossEntropyLoss()

    verify_experiment_config(model, optimizer, SEEDS, device)

    train_joint(model, train_loader, optimizer, criterion, device, TOTAL_EPOCHS)

    accuracy = evaluate_joint(model, test_loader, device)

    print(f"\nSeed {seed}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%\n")

    csv_path = os.path.join(RESULTS_DIR, f"joint_seed_{seed}.csv")
    save_seed_csv(seed, accuracy, csv_path)

    return {"seed": seed, "accuracy": accuracy}


def run_joint_experiment(seeds: List[int] = SEEDS) -> Dict:
    """
    Run the complete three-seed joint-training upper-bound experiment.
    """
    device = get_device()

    print("=" * 40)
    print("Joint Training Upper Bound")
    print("=" * 40 + "\n")
    print(f"Device: {device}\n")

    seed_results = [run_single_seed(seed, device) for seed in seeds]

    accuracies = [r["accuracy"] for r in seed_results]
    summary = {
        "mean": statistics.mean(accuracies),
        "std": statistics.stdev(accuracies),
    }

    print("=" * 40)
    print("Three-Seed Joint Training Summary")
    print("=" * 40 + "\n")
    print(f"Mean Accuracy: {summary['mean'] * 100:.2f}%")
    print(f"Std Accuracy:  {summary['std'] * 100:.2f}%")

    save_summary_csv(seed_results, summary, os.path.join(RESULTS_DIR, "joint_summary.csv"))

    return {"seed_results": seed_results, "summary": summary}


if __name__ == "__main__":
    run_joint_experiment()