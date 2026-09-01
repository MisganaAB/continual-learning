"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task 8: Diagnosis (Section 4) -- Feature Probe

The baseline sequential model ends up near 0% accuracy on Task 1 after
training through Task 5. Two hypotheses could explain this:

    H1 - Features destroyed:
         The shared feature extractor no longer produces a representation
         that separates digit 0 from digit 1. The information is gone.

    H2 - Output layer biased:
         The feature extractor still separates 0 from 1 internally, but
         the final 10-way output layer has learned that classes 0/1 never
         appear anymore and stopped routing to them. The information is
         still there; only the classifier stopped using it.

DIAGNOSTIC (feature probe):
    1. Train the normal sequential baseline through all 5 tasks
       (train_sequential), exactly as in the existing baseline.
    2. Freeze the FINAL model's feature extractor (never updated again).
    3. Extract 128-dim features for Task 1's train/test images using ONLY
       that frozen feature extractor.
    4. Train a brand-new nn.Linear(128, 2) probe -- fresh random init, its
       own optimizer, no connection whatsoever to the original 10-way
       classifier -- using ONLY the frozen Task 1 training features.
    5. Evaluate the probe on Task 1 test features.
    6. Compare:
         A. original final-model accuracy on Task 1 test set
         B. fresh probe accuracy on Task 1 test set (from frozen features)

Because the probe's weights are independent of the original classifier,
A and B can come out very differently, and that difference is exactly
what distinguishes H1 from H2:
    - probe near chance (~50%)        -> H1 (representation lost the info)
    - probe well above chance (>=80%) -> H2 (info still linearly present)
    - anything in between             -> INCONCLUSIVE (no forced verdict)

This module does NOT modify model.py, data.py, train.py, evaluate.py,
metrics.py, run_baseline.py, or joint_train.py. It reuses their existing
functions (setup_split_mnist, train_sequential, evaluate_task) rather than
duplicating training/evaluation logic.
"""

import csv
import os
import statistics
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data import set_seed, setup_split_mnist
from train import train_sequential
from evaluate import evaluate_task, get_device


# ---------------------------------------------------------------------------
# Fixed configuration
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456]
RESULTS_DIR = "results"

# Chance level for this binary (0 vs 1) probe task.
PROBE_CHANCE_LEVEL = 0.5

# Verdict thresholds, applied to the MEASURED probe accuracy -- the verdict
# is derived from these fixed, documented thresholds, never hard-coded per
# run. Anything strictly between the two thresholds is reported as
# INCONCLUSIVE rather than being forced into H1 or H2.
NEAR_CHANCE_THRESHOLD = 0.60   # probe accuracy <= this -> supports H1
STRONG_RECOVERY_THRESHOLD = 0.80  # probe accuracy >= this -> supports H2

# Small, fixed probe-training configuration. Deliberately simple (a single
# linear layer) and NOT tuned per seed, since the question is whether the
# frozen features are linearly separable, not how well we can optimize a
# probe.
PROBE_FEATURE_DIM = 128  # matches MLP.feature_extractor's output size
PROBE_EPOCHS = 20
PROBE_LR = 0.1
PROBE_BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Feature extraction (frozen feature extractor, never updated)
# ---------------------------------------------------------------------------
def extract_features(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run images through the FINAL model's frozen feature_extractor only
    (never through its classifier) and collect the resulting 128-dim
    features together with the original (never remapped) labels.

    Uses torch.no_grad() and model.eval() so this can never accidentally
    update the original model's weights.
    """
    model.eval()
    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            flattened = images.view(images.size(0), -1)  # [batch, 784]
            features = model.feature_extractor(flattened)  # [batch, 128]
            all_features.append(features.cpu())
            all_labels.append(labels)

    return torch.cat(all_features), torch.cat(all_labels)


# ---------------------------------------------------------------------------
# Fresh linear probe: independent init, independent optimizer, never
# touches or updates the original MLP.
# ---------------------------------------------------------------------------
def train_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    seed: int,
) -> nn.Module:
    """
    Train a brand-new nn.Linear(128, 2) probe from scratch on frozen
    Task 1 training features. Task 1's original MNIST labels are exactly
    {0, 1}, which already match the probe's two output indices, so no
    remapping is needed.

    The probe is seeded independently (with the same seed value used for
    that run, for reproducibility) so its initialization does not silently
    inherit state from the main training run.
    """
    set_seed(seed)
    probe = nn.Linear(PROBE_FEATURE_DIM, 2).to(device)
    optimizer = torch.optim.SGD(probe.parameters(), lr=PROBE_LR)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(features, labels)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=PROBE_BATCH_SIZE, shuffle=True, generator=generator
    )

    probe.train()
    for _ in range(PROBE_EPOCHS):
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = probe(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

    return probe


def evaluate_probe(probe: nn.Module, features: torch.Tensor, labels: torch.Tensor, device: torch.device) -> float:
    """Evaluate the probe on (frozen) features, argmax over its 2 outputs."""
    probe.eval()
    with torch.no_grad():
        features = features.to(device)
        labels = labels.to(device)
        logits = probe(features)
        predictions = torch.argmax(logits, dim=1)
        correct = (predictions == labels).sum().item()
    return correct / len(labels)


# ---------------------------------------------------------------------------
# Verdict logic -- derived purely from the measured probe accuracy against
# fixed thresholds, never hard-coded per run.
# ---------------------------------------------------------------------------
def determine_verdict(probe_accuracy: float) -> str:
    """
    H1 if the probe is near chance (info is gone from the representation).
    H2 if the probe is well above chance (info is still linearly present).
    INCONCLUSIVE if it falls in between -- we do not force a verdict.
    """
    if probe_accuracy <= NEAR_CHANCE_THRESHOLD:
        return "H1"
    elif probe_accuracy >= STRONG_RECOVERY_THRESHOLD:
        return "H2"
    return "INCONCLUSIVE"


def determine_overall_verdict(seed_verdicts: List[str]) -> str:
    """Overall verdict is only H1/H2 if ALL seeds agree; otherwise INCONCLUSIVE."""
    unique_verdicts = set(seed_verdicts)
    if len(unique_verdicts) == 1 and "INCONCLUSIVE" not in unique_verdicts:
        return unique_verdicts.pop()
    return "INCONCLUSIVE"


# ---------------------------------------------------------------------------
# Per-seed diagnosis
# ---------------------------------------------------------------------------
def run_diagnosis_single_seed(seed: int, device: torch.device) -> Dict:
    """
    Run the full feature-probe diagnostic for ONE seed:
        setup_split_mnist(seed) -> train_sequential (full baseline)
            -> freeze final feature extractor
            -> extract Task 1 train/test features
            -> train fresh linear probe on Task 1 train features
            -> measure (A) original model accuracy, (B) probe accuracy
    """
    print("=" * 60)
    print(f"Diagnosis -- seed {seed}")
    print("=" * 60)

    # Reuse the existing baseline exactly as-is -- same tasks object shared
    # between training and evaluation, same fixed hyperparameters.
    tasks = setup_split_mnist(seed=seed)
    training_result = train_sequential(seed=seed, tasks=tasks)
    model = training_result["model"]  # final model, after finishing Task 5

    task1 = tasks[0]  # Task 1 = classes (0, 1)

    # (A) Original 10-way classifier's Task 1 accuracy after Task 5 --
    # reuses evaluate_task from evaluate.py rather than reimplementing it.
    original_accuracy = evaluate_task(model, task1["test_loader"], device)

    # Extract FROZEN features (no_grad, model.eval() inside extract_features)
    # for Task 1 train/test images from the FINAL feature extractor.
    train_features, train_labels = extract_features(model, task1["train_loader"], device)
    test_features, test_labels = extract_features(model, task1["test_loader"], device)

    # (B) Fresh linear probe, trained only on frozen Task 1 features,
    # completely independent of the original classifier's weights.
    probe = train_probe(train_features, train_labels, device, seed=seed)
    probe_accuracy = evaluate_probe(probe, test_features, test_labels, device)

    verdict = determine_verdict(probe_accuracy)

    print(f"\nOriginal final model Task 1 accuracy: {original_accuracy * 100:.2f}%")
    print(f"Fresh linear probe Task 1 accuracy:   {probe_accuracy * 100:.2f}%")
    print(f"Probe chance level:                   {PROBE_CHANCE_LEVEL * 100:.2f}%")
    print(f"Verdict: {verdict}\n")

    return {
        "seed": seed,
        "original_task1_accuracy": original_accuracy,
        "probe_task1_accuracy": probe_accuracy,
        "probe_chance": PROBE_CHANCE_LEVEL,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# CSV saving
# ---------------------------------------------------------------------------
def save_diagnosis_csv(seed_results: List[Dict], summary: Dict, filepath: str) -> None:
    """
    Save results/diagnosis_summary.csv with one row per seed plus a final
    "mean" row (verdict left blank for the mean row, since a verdict is
    per-seed evidence, not an average). Full precision values are stored;
    rounding only happens when printing to the console.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["seed", "original_task1_accuracy", "probe_task1_accuracy", "probe_chance", "verdict"]
        )
        for r in seed_results:
            writer.writerow(
                [r["seed"], r["original_task1_accuracy"], r["probe_task1_accuracy"], r["probe_chance"], r["verdict"]]
            )
        writer.writerow(
            ["mean", summary["original_accuracy_mean"], summary["probe_accuracy_mean"], PROBE_CHANCE_LEVEL, ""]
        )

    print(f"Diagnosis summary saved to: {filepath}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def print_diagnostic_predictions() -> None:
    """Print the pre-registered predictions for each hypothesis BEFORE running anything."""
    print("=" * 60)
    print("DIAGNOSTIC PREDICTIONS")
    print("=" * 60)
    print()
    print("H1 - Features destroyed:")
    print("If the fresh linear probe on frozen final features performs")
    print("near chance (~50%), this supports H1.")
    print()
    print("H2 - Output layer biased:")
    print("If the fresh linear probe performs strongly above chance while")
    print("the original classifier remains near 0%, this supports H2.")
    print()


def run_diagnosis(seeds: List[int] = SEEDS) -> Dict:
    """Run the complete three-seed feature-probe diagnostic."""
    device = get_device()
    print(f"Device: {device}\n")

    print_diagnostic_predictions()

    seed_results = [run_diagnosis_single_seed(seed, device) for seed in seeds]

    original_accuracies = [r["original_task1_accuracy"] for r in seed_results]
    probe_accuracies = [r["probe_task1_accuracy"] for r in seed_results]
    seed_verdicts = [r["verdict"] for r in seed_results]

    summary = {
        "original_accuracy_mean": statistics.mean(original_accuracies),
        "original_accuracy_std": statistics.stdev(original_accuracies),
        "probe_accuracy_mean": statistics.mean(probe_accuracies),
        "probe_accuracy_std": statistics.stdev(probe_accuracies),
        "overall_verdict": determine_overall_verdict(seed_verdicts),
    }

    print("=" * 60)
    print("THREE-SEED DIAGNOSIS SUMMARY")
    print("=" * 60)
    print()
    print("Original Task 1 accuracy:")
    print(f"Mean: {summary['original_accuracy_mean'] * 100:.2f}%")
    print(f"Std: {summary['original_accuracy_std'] * 100:.2f}%")
    print()
    print("Probe Task 1 accuracy:")
    print(f"Mean: {summary['probe_accuracy_mean'] * 100:.2f}%")
    print(f"Std: {summary['probe_accuracy_std'] * 100:.2f}%")
    print()
    print(f"Overall diagnosis: {summary['overall_verdict']}")
    print()
    print("WHAT THE EVIDENCE CANNOT RULE OUT:")
    print(
        "This probe only shows whether Task 1 information is LINEARLY "
        "recoverable from the final frozen representation using a single "
        "linear layer. A high probe accuracy supports H2 (the output layer, "
        "not the representation, is the main source of the observed "
        "forgetting), but it cannot rule out: subtler forms of representation "
        "drift that a linear probe is not sensitive to, information that is "
        "only recoverable through a nonlinear readout, or more complex "
        "interactions between the feature extractor and the original "
        "classifier that jointly produced the observed forgetting."
    )

    save_diagnosis_csv(seed_results, summary, os.path.join(RESULTS_DIR, "diagnosis_summary.csv"))

    return {"seed_results": seed_results, "summary": summary}


if __name__ == "__main__":
    run_diagnosis()