"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task: EWC Linear Probe Diagnostic

This is a READ-ONLY diagnostic that determines whether the EWC final feature
extractor still contains linearly recoverable Task 1 information.

It uses the same methodology as diagnose.py:
    1. Load FINAL EWC checkpoint (Task 5) for each seed
    2. Freeze the feature extractor
    3. Extract Task 1 training/test features
    4. Train a fresh nn.Linear(128, 2) probe
    5. Evaluate on Task 1 test set
    6. Compare against baseline feature-probe result

This is a direct comparison to the baseline diagnosis that found Task 1
information remained linearly recoverable (probe accuracy ~99.94%) in the
baseline final feature extractor.

Usage:
    python src/diagnose_ewc_linear_probe.py
"""

import os
import csv
import statistics
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data import set_seed, setup_split_mnist
from model import MLP
from evaluate import evaluate_task, get_device


# ---------------------------------------------------------------------------
# Fixed configuration - IDENTICAL to diagnose.py
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456]
RESULTS_DIR = "results"
CHECKPOINT_PATTERN = "ewc_checkpoints_seed_{seed}.pt"

# Chance level for binary (0 vs 1) probe task
PROBE_CHANCE_LEVEL = 0.5

# Verdict thresholds - identical to diagnose.py
NEAR_CHANCE_THRESHOLD = 0.60   # probe accuracy <= this -> supports H1
STRONG_RECOVERY_THRESHOLD = 0.80  # probe accuracy >= this -> supports H2

# Probe configuration - IDENTICAL to diagnose.py
PROBE_FEATURE_DIM = 128  # matches MLP.feature_extractor's output size
PROBE_EPOCHS = 20
PROBE_LR = 0.1
PROBE_BATCH_SIZE = 64

# Known baseline result from diagnose.py (from the actual run)
BASELINE_PROBE_MEAN = 0.9994  # ~99.94%


# ---------------------------------------------------------------------------
# Feature extraction - IDENTICAL to diagnose.py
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
# Fresh linear probe - IDENTICAL to diagnose.py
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


def evaluate_probe(
    probe: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device
) -> float:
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
# Verdict logic - IDENTICAL to diagnose.py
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
# Load EWC checkpoint
# ---------------------------------------------------------------------------
def load_ewc_checkpoint(seed: int) -> Dict:
    """Load the EWC checkpoint for a given seed."""
    filepath = os.path.join(RESULTS_DIR, CHECKPOINT_PATTERN.format(seed=seed))
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"EWC checkpoint not found: {filepath}")

    data = torch.load(filepath, map_location='cpu')

    # Validate checkpoint structure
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

    if data["seed"] != seed:
        raise ValueError(f"Seed {seed}: Expected seed {seed}, got {data['seed']}")

    if data["history_task_ids"] != [1, 2, 3, 4, 5]:
        raise ValueError(
            f"Seed {seed}: Expected history_task_ids [1,2,3,4,5], "
            f"got {data['history_task_ids']}"
        )

    if 5 not in data["checkpoints"]:
        raise ValueError(f"Seed {seed}: Task 5 checkpoint not found")

    return data


# ---------------------------------------------------------------------------
# Per-seed diagnosis
# ---------------------------------------------------------------------------
def run_diagnosis_single_seed(seed: int, device: torch.device) -> Dict:
    """
    Run the feature-probe diagnostic for ONE seed:
        load EWC checkpoint -> load Task 5 model -> freeze feature extractor
            -> extract Task 1 train/test features
            -> train fresh linear probe on Task 1 train features
            -> measure (A) original model accuracy, (B) probe accuracy
    """
    # Step 1: Load EWC checkpoint
    checkpoint_data = load_ewc_checkpoint(seed)
    lambda_ewc = checkpoint_data["lambda_ewc"]

    print("=" * 60)
    print(f"EWC λ={lambda_ewc} Feature Probe -- seed {seed}")
    print("=" * 60)
    print(f"EWC lambda: {lambda_ewc}")

    # Step 2: Create fresh model and load Task 5 checkpoint
    model = MLP().to(device)
    model.load_state_dict(checkpoint_data["checkpoints"][5])

    # Explicitly put the model in eval mode and freeze the feature
    # extractor's parameters. torch.no_grad() during extraction already
    # guarantees no weights are updated; this makes that intent explicit
    # and prevents any accidental gradient flow into the feature extractor
    # if this function is ever reused elsewhere.
    model.eval()

    for param in model.feature_extractor.parameters():
        param.requires_grad = False

    # Step 3: Build Split-MNIST tasks using the same seed
    tasks = setup_split_mnist(seed=seed)
    task1 = tasks[0]  # Task 1 = classes (0, 1)

    # Step 4: (A) Original 10-way classifier's Task 1 accuracy
    # Reuse evaluate_task from evaluate.py
    original_accuracy = evaluate_task(model, task1["test_loader"], device)

    # Step 5: Extract FROZEN features from the feature extractor
    train_features, train_labels = extract_features(
        model, task1["train_loader"], device
    )
    test_features, test_labels = extract_features(
        model, task1["test_loader"], device
    )

    # Step 6: (B) Fresh linear probe, trained only on frozen Task 1 features
    probe = train_probe(train_features, train_labels, device, seed=seed)
    probe_accuracy = evaluate_probe(probe, test_features, test_labels, device)

    # Step 7: Determine verdict
    verdict = determine_verdict(probe_accuracy)

    print(f"\nOriginal EWC final model Task 1 accuracy: {original_accuracy * 100:.2f}%")
    print(f"Fresh linear probe Task 1 accuracy:   {probe_accuracy * 100:.2f}%")
    print(f"Probe chance level:                   {PROBE_CHANCE_LEVEL * 100:.2f}%")
    print(f"Verdict: {verdict}\n")

    return {
        "seed": seed,
        "lambda_ewc": lambda_ewc,
        "original_task1_accuracy": original_accuracy,
        "probe_task1_accuracy": probe_accuracy,
        "probe_chance": PROBE_CHANCE_LEVEL,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# CSV saving
# ---------------------------------------------------------------------------
def save_diagnosis_csv(
    seed_results: List[Dict],
    summary: Dict,
    filepath: str
) -> None:
    """
    Save results/ewc_linear_probe_diagnosis.csv with one row per seed plus
    a final "mean" row.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed",
            "original_task1_accuracy",
            "probe_task1_accuracy",
            "probe_chance",
            "verdict"
        ])

        for r in seed_results:
            writer.writerow([
                r["seed"],
                r["original_task1_accuracy"],
                r["probe_task1_accuracy"],
                r["probe_chance"],
                r["verdict"]
            ])

        writer.writerow([
            "mean",
            summary["original_accuracy_mean"],
            summary["probe_accuracy_mean"],
            PROBE_CHANCE_LEVEL,
            ""
        ])

    print(f"Diagnosis summary saved to: {filepath}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def print_diagnostic_predictions() -> None:
    """Print the pre-registered predictions for each hypothesis BEFORE running anything."""
    print("=" * 60)
    print("EWC FEATURE PROBE DIAGNOSTIC PREDICTIONS")
    print("=" * 60)
    print()
    print("H1 - Features destroyed:")
    print("If the fresh linear probe on frozen EWC final features performs")
    print("near chance (~50%), this supports H1.")
    print()
    print("H2 - Output layer biased:")
    print("If the fresh linear probe performs strongly above chance while")
    print("the original classifier remains near 0%, this supports H2.")
    print()
    print("COMPARISON TO BASELINE:")
    print(f"Baseline fresh-probe Task 1 mean: ~{BASELINE_PROBE_MEAN * 100:.2f}%")
    print("This diagnostic will reveal whether EWC preserved the linear")
    print("recoverability of Task 1 information in the feature representation.")
    print()


def run_diagnosis(seeds: List[int] = SEEDS) -> Dict:
    """Run the complete three-seed EWC feature-probe diagnostic."""
    device = get_device()
    print(f"Device: {device}\n")

    print_diagnostic_predictions()

    seed_results = [run_diagnosis_single_seed(seed, device) for seed in seeds]

    # Verify all seeds used the same lambda
    lambda_values = [r["lambda_ewc"] for r in seed_results]
    if len(set(lambda_values)) != 1:
        raise ValueError(
            f"Inconsistent EWC lambda values across seeds: {lambda_values}\n"
            f"Expected all seeds to use the same lambda value."
        )
    lambda_ewc = lambda_values[0]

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
    print("THREE-SEED EWC FEATURE-PROBE SUMMARY")
    print("=" * 60)
    print()
    print("Original EWC Task 1 accuracy:")
    print(f"Mean: {summary['original_accuracy_mean'] * 100:.2f}%")
    print(f"Std: {summary['original_accuracy_std'] * 100:.2f}%")
    print()
    print("Probe Task 1 accuracy:")
    print(f"Mean: {summary['probe_accuracy_mean'] * 100:.2f}%")
    print(f"Std: {summary['probe_accuracy_std'] * 100:.2f}%")
    print()
    print(f"Overall diagnosis: {summary['overall_verdict']}")
    print()

    print("COMPARISON TO BASELINE:")
    print("-" * 40)
    print(f"Baseline fresh-probe Task 1 mean: ~{BASELINE_PROBE_MEAN * 100:.2f}%")
    print(f"EWC λ={lambda_ewc} fresh-probe Task 1 mean: {summary['probe_accuracy_mean'] * 100:.2f}%")
    print()
    print("Individual seed probe accuracies:")
    for r in seed_results:
        print(f"  Seed {r['seed']}: {r['probe_task1_accuracy'] * 100:.2f}% (verdict: {r['verdict']})")
    print()

    # Interpretation
    print("INTERPRETATION:")
    print("-" * 40)

    if summary["overall_verdict"] == "H1":
        print("H1 is supported: Task 1 information is NOT linearly recoverable")
        print("from the EWC final feature representation.")
        print("This suggests representation-level degradation is involved")
        print("in EWC's forgetting.")
    elif summary["overall_verdict"] == "H2":
        print("H2 is supported: Task 1 information REMAINS linearly recoverable")
        print("from the EWC final feature representation.")
        print("The forgetting is substantially associated with the output/classifier")
        print("side rather than complete loss of information from the representation.")
        print("This is consistent with the baseline diagnostic result.")
    else:
        print("INCONCLUSIVE: The evidence is mixed across seeds.")
        print("Different seeds show different patterns of linear recoverability.")
    print()

    print("WHAT THE EVIDENCE CANNOT RULE OUT:")
    print("-" * 40)
    print("This probe only shows whether Task 1 information is LINEARLY")
    print("recoverable from the final frozen representation using a single")
    print("linear layer. A high probe accuracy supports H2 (the output layer,")
    print("not the representation, is the main source of the observed")
    print("forgetting), but it cannot rule out: subtler forms of representation")
    print("drift that a linear probe is not sensitive to, information that is")
    print("only recoverable through a nonlinear readout, or more complex")
    print("interactions between the feature extractor and the original")
    print("classifier that jointly produced the observed forgetting.")
    print()

    # Also compare to baseline H2 finding
    if summary["probe_accuracy_mean"] >= STRONG_RECOVERY_THRESHOLD:
        print("NOTE: The EWC feature probe supports the same H2 finding as the")
        print("baseline diagnostic: Task 1 information remains linearly recoverable.")
        print("This suggests EWC's failure to reduce forgetting is NOT due to")
        print("destroying the feature representation, but rather due to other")
        print("factors (e.g., insufficient protection of the feature extractor,")
        print("classifier bias, or the specific EWC implementation details).")

    save_diagnosis_csv(
        seed_results,
        summary,
        os.path.join(RESULTS_DIR, "ewc_linear_probe_diagnosis.csv")
    )

    return {"seed_results": seed_results, "summary": summary}


if __name__ == "__main__":
    run_diagnosis()