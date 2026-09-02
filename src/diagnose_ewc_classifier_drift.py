"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task: EWC Classifier Drift Diagnostic (Corrected)

This is a READ-ONLY diagnostic that analyzes how the EWC classifier drifts
across sequential training, with a focus on Task 1 (classes 0 and 1).

It loads saved EWC checkpoints and performs quantitative analysis of:
    1. Task 1 classifier row drift (checkpoint 1 -> checkpoint 5)
    2. Task 1 classifier drift across all task transitions
    3. Post-learning drift for later-task classifier rows
    4. Task 1 logit evolution
    5. Prediction distribution for Task 1 examples
    6. Classifier alignment with final feature representation
    7. Bias toward later-task classes

Important methodological note:
    - Task 1 rows (0, 1) were trained at checkpoint 1, so their subsequent
      movement provides a meaningful measure of classifier drift during
      continual learning.
    - Rows 2-9 at checkpoint 1 were NOT trained yet, so comparing them to
      checkpoint 5 would be meaningless. Instead, we compare each later
      task's first checkpoint to the final checkpoint.

This diagnostic complements the feature-probe diagnostic (diagnose_ewc_linear_probe.py)
by investigating whether the classifier, rather than the representation, is
the source of forgetting.

Usage:
    python src/diagnose_ewc_classifier_drift.py
"""

import os
import csv
import statistics
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import set_seed, setup_split_mnist
from model import MLP
from evaluate import evaluate_task, get_device


# ---------------------------------------------------------------------------
# Fixed configuration
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456]
RESULTS_DIR = "results"
CHECKPOINT_PATTERN = "ewc_checkpoints_seed_{seed}.pt"

# Probe configuration - IDENTICAL to diagnose_ewc_linear_probe.py
PROBE_FEATURE_DIM = 128
PROBE_EPOCHS = 20
PROBE_LR = 0.1
PROBE_BATCH_SIZE = 64

# Small epsilon to avoid division by zero
EPS = 1e-12

# Parameter names
CLASSIFIER_WEIGHT = "classifier.weight"
CLASSIFIER_BIAS = "classifier.bias"

# Task class mapping
TASK_CLASSES = {
    1: [0, 1],
    2: [2, 3],
    3: [4, 5],
    4: [6, 7],
    5: [8, 9],
}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def load_ewc_checkpoint(seed: int) -> Dict:
    """Load and validate EWC checkpoint for a given seed."""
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
    
    for task_id in [1, 2, 3, 4, 5]:
        if task_id not in data["checkpoints"]:
            raise ValueError(f"Seed {seed}: Task {task_id} checkpoint not found")
    
    return data


def load_model_from_checkpoint(
    checkpoint_data: Dict,
    task_id: int,
    device: torch.device
) -> nn.Module:
    """Load a specific task checkpoint into a fresh model."""
    model = MLP().to(device)
    model.load_state_dict(checkpoint_data["checkpoints"][task_id])
    model.eval()
    return model


def extract_classifier_parameters(
    model: nn.Module
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract classifier.weight and classifier.bias from a model."""
    return model.classifier.weight.detach().cpu(), model.classifier.bias.detach().cpu()


def compute_row_movement(
    w1: torch.Tensor,
    w2: torch.Tensor,
    row_index: int
) -> Dict:
    """
    Compute movement statistics for a specific classifier row.
    
    Args:
        w1: Weight tensor from first checkpoint [10, 128]
        w2: Weight tensor from second checkpoint [10, 128]
        row_index: Which row to analyze
    
    Returns:
        Dictionary with movement statistics
    """
    row1 = w1[row_index]
    row2 = w2[row_index]
    
    l2_movement = torch.norm(row2 - row1).item()
    w1_norm = torch.norm(row1).item() + EPS
    relative_movement = l2_movement / w1_norm
    cos_sim = F.cosine_similarity(row1.unsqueeze(0), row2.unsqueeze(0)).item()
    
    return {
        "row": row_index,
        "l2_movement": l2_movement,
        "relative_movement": relative_movement,
        "cosine_similarity": cos_sim,
    }


def compute_bias_movement(
    b1: torch.Tensor,
    b2: torch.Tensor,
    row_index: int
) -> float:
    """Compute bias movement for a specific row."""
    return abs(b2[row_index].item() - b1[row_index].item())


def compute_task_rows_movement(
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    task_id: int
) -> Dict:
    """
    Compute movement statistics for all rows in a task.
    
    Args:
        w1, w2: Weight tensors [10, 128]
        b1, b2: Bias tensors [10]
        task_id: Task number (1-5)
    
    Returns:
        Dictionary with movement statistics
    """
    classes = TASK_CLASSES[task_id]
    
    row_movements = []
    row_cosines = []
    bias_movements = []
    
    for c in classes:
        row_stats = compute_row_movement(w1, w2, c)
        row_movements.append(row_stats["l2_movement"])
        row_cosines.append(row_stats["cosine_similarity"])
        bias_movements.append(compute_bias_movement(b1, b2, c))
    
    return {
        "task_id": task_id,
        "classes": classes,
        "per_row": [
            {
                "class": c,
                "l2_movement": row_movements[i],
                "cosine_similarity": row_cosines[i],
                "bias_movement": bias_movements[i],
            }
            for i, c in enumerate(classes)
        ],
        "mean_movement": statistics.mean(row_movements) if row_movements else 0.0,
        "std_movement": statistics.stdev(row_movements) if len(row_movements) > 1 else 0.0,
        "mean_cosine": statistics.mean(row_cosines) if row_cosines else 0.0,
        "std_cosine": statistics.stdev(row_cosines) if len(row_cosines) > 1 else 0.0,
        "mean_bias_movement": statistics.mean(bias_movements) if bias_movements else 0.0,
        "std_bias_movement": statistics.stdev(bias_movements) if len(bias_movements) > 1 else 0.0,
    }


# ---------------------------------------------------------------------------
# Experiment 1: Task 1 classifier drift (checkpoint 1 -> checkpoint 5)
# ---------------------------------------------------------------------------
def experiment_task1_drift(
    checkpoint_data: Dict,
    seed: int,
    device: torch.device
) -> Dict:
    """
    Compare Task 1 classifier rows (0 and 1) between checkpoint 1 and 5.
    These rows were trained at checkpoint 1, so their movement is meaningful.
    """
    model_t1 = load_model_from_checkpoint(checkpoint_data, 1, device)
    model_final = load_model_from_checkpoint(checkpoint_data, 5, device)
    
    w_t1, b_t1 = extract_classifier_parameters(model_t1)
    w_final, b_final = extract_classifier_parameters(model_final)
    
    # Task 1 rows (0, 1)
    task1_movement = compute_task_rows_movement(w_t1, w_final, b_t1, b_final, 1)
    
    # Also get individual row stats for detailed printing
    row0_stats = compute_row_movement(w_t1, w_final, 0)
    row1_stats = compute_row_movement(w_t1, w_final, 1)
    bias0 = compute_bias_movement(b_t1, b_final, 0)
    bias1 = compute_bias_movement(b_t1, b_final, 1)
    
    return {
        "seed": seed,
        "task1_movement": task1_movement,
        "row0": {
            "l2_movement": row0_stats["l2_movement"],
            "relative_movement": row0_stats["relative_movement"],
            "cosine_similarity": row0_stats["cosine_similarity"],
            "bias_movement": bias0,
        },
        "row1": {
            "l2_movement": row1_stats["l2_movement"],
            "relative_movement": row1_stats["relative_movement"],
            "cosine_similarity": row1_stats["cosine_similarity"],
            "bias_movement": bias1,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 2: Task 1 drift across all transitions
# ---------------------------------------------------------------------------
def experiment_task1_transition_drift(
    checkpoint_data: Dict,
    seed: int,
    device: torch.device
) -> Dict:
    """
    Track Task 1 classifier rows (0, 1) across all task transitions.
    This reveals which subsequent task caused the largest drift.
    """
    results = {"seed": seed, "transitions": []}
    
    models = {}
    for task_id in [1, 2, 3, 4, 5]:
        models[task_id] = load_model_from_checkpoint(checkpoint_data, task_id, device)
    
    for task_id in [1, 2, 3, 4]:
        w_curr, b_curr = extract_classifier_parameters(models[task_id])
        w_next, b_next = extract_classifier_parameters(models[task_id + 1])
        
        movement = compute_task_rows_movement(w_curr, w_next, b_curr, b_next, 1)
        
        results["transitions"].append({
            "transition": f"T{task_id}->T{task_id+1}",
            "task1_movement": movement,
        })
    
    return results


# ---------------------------------------------------------------------------
# Experiment 3: Post-learning drift for later-task rows
# ---------------------------------------------------------------------------
def experiment_post_learning_drift(
    checkpoint_data: Dict,
    seed: int,
    device: torch.device
) -> Dict:
    """
    For tasks 2-4, compare their first learned checkpoint to the final checkpoint.
    This measures post-learning drift for rows that were trained and then later
    exposed to subsequent tasks.
    
    Task 5 has no subsequent checkpoint, so it's excluded.
    """
    results = {"seed": seed, "tasks": {}}
    
    models = {}
    for task_id in [1, 2, 3, 4, 5]:
        models[task_id] = load_model_from_checkpoint(checkpoint_data, task_id, device)
    
    # For tasks 2, 3, 4: compare first learned checkpoint to final
    for task_id in [2, 3, 4]:
        w_first, b_first = extract_classifier_parameters(models[task_id])
        w_final, b_final = extract_classifier_parameters(models[5])
        
        movement = compute_task_rows_movement(w_first, w_final, b_first, b_final, task_id)
        results["tasks"][task_id] = movement
    
    return results


# ---------------------------------------------------------------------------
# Experiment 4: Task 1 logit analysis
# ---------------------------------------------------------------------------
def experiment_logit_analysis(
    checkpoint_data: Dict,
    seed: int,
    device: torch.device
) -> Dict:
    """Analyze logit evolution for Task 1 examples."""
    model_t1 = load_model_from_checkpoint(checkpoint_data, 1, device)
    model_final = load_model_from_checkpoint(checkpoint_data, 5, device)
    
    tasks = setup_split_mnist(seed=seed)
    task1_loader = tasks[0]["test_loader"]
    
    all_logits_t1 = []
    all_logits_final = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in task1_loader:
            images = images.to(device)
            logits_t1 = model_t1(images)
            logits_final = model_final(images)
            all_logits_t1.append(logits_t1.cpu())
            all_logits_final.append(logits_final.cpu())
            all_labels.append(labels)
    
    logits_t1 = torch.cat(all_logits_t1)  # [N, 10]
    logits_final = torch.cat(all_logits_final)
    labels = torch.cat(all_labels)  # [N]
    
    # Accuracies
    preds_t1 = torch.argmax(logits_t1, dim=1)
    preds_final = torch.argmax(logits_final, dim=1)
    acc_t1 = (preds_t1 == labels).float().mean().item()
    acc_final = (preds_final == labels).float().mean().item()
    
    # Mean absolute logit changes for Task 1 outputs (0, 1) and others
    logit_change_class0 = torch.abs(logits_final[:, 0] - logits_t1[:, 0]).mean().item()
    logit_change_class1 = torch.abs(logits_final[:, 1] - logits_t1[:, 1]).mean().item()
    logit_change_others = torch.abs(logits_final[:, 2:] - logits_t1[:, 2:]).mean().item()
    
    # Mean logit for correct class
    correct_logit_t1 = logits_t1[torch.arange(len(labels)), labels].mean().item()
    correct_logit_final = logits_final[torch.arange(len(labels)), labels].mean().item()
    
    # Logit margins
    def compute_margin(logits, labels):
        """Compute margin = logit(correct) - max(logit(other))."""
        margins = []
        for i in range(len(labels)):
            correct_logit = logits[i, labels[i]]
            other_logits = torch.cat([logits[i, :labels[i]], logits[i, labels[i]+1:]])
            if other_logits.numel() > 0:
                max_other = other_logits.max()
            else:
                max_other = torch.tensor(-float('inf'))
            margins.append((correct_logit - max_other).item())
        return margins
    
    margins_t1 = compute_margin(logits_t1, labels)
    margins_final = compute_margin(logits_final, labels)
    margin_t1_mean = statistics.mean(margins_t1)
    margin_final_mean = statistics.mean(margins_final)
    
    # Prediction categories for final model
    later_mask = preds_final >= 2
    later_count = later_mask.sum().item()
    total = len(labels)
    
    return {
        "seed": seed,
        "acc_t1": acc_t1,
        "acc_final": acc_final,
        "logit_change_class0": logit_change_class0,
        "logit_change_class1": logit_change_class1,
        "logit_change_others": logit_change_others,
        "correct_logit_t1": correct_logit_t1,
        "correct_logit_final": correct_logit_final,
        "margin_t1_mean": margin_t1_mean,
        "margin_final_mean": margin_final_mean,
        "total_examples": total,
        "final_later_classes": later_count,
        "final_percentage_later": later_count / total * 100 if total > 0 else 0,
    }


# ---------------------------------------------------------------------------
# Experiment 5: Prediction distribution
# ---------------------------------------------------------------------------
def experiment_prediction_distribution(
    checkpoint_data: Dict,
    seed: int,
    device: torch.device
) -> Dict:
    """Analyze prediction distribution for Task 1 examples."""
    model_final = load_model_from_checkpoint(checkpoint_data, 5, device)
    
    tasks = setup_split_mnist(seed=seed)
    task1_loader = tasks[0]["test_loader"]
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in task1_loader:
            images = images.to(device)
            logits = model_final(images)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels)
    
    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    
    results = {"seed": seed, "true_class_0": {}, "true_class_1": {}}
    
    for true_class in [0, 1]:
        mask = labels == true_class
        if mask.sum() > 0:
            preds_masked = preds[mask]
            total = mask.sum().item()
            for pred_class in range(10):
                count = (preds_masked == pred_class).sum().item()
                results[f"true_class_{true_class}"][f"pred_{pred_class}"] = {
                    "count": count,
                    "percentage": count / total * 100 if total > 0 else 0
                }
    
    return results


# ---------------------------------------------------------------------------
# Experiment 6: Classifier alignment with final features
# ---------------------------------------------------------------------------
def experiment_classifier_alignment(
    checkpoint_data: Dict,
    seed: int,
    device: torch.device
) -> Dict:
    """Compare final classifier with a fresh linear probe."""
    # Load final model
    model_final = load_model_from_checkpoint(checkpoint_data, 5, device)
    
    # Extract features
    tasks = setup_split_mnist(seed=seed)
    task1 = tasks[0]
    
    train_features, train_labels = extract_features(
        model_final, task1["train_loader"], device
    )
    test_features, test_labels = extract_features(
        model_final, task1["test_loader"], device
    )
    
    # Train fresh probe
    probe = train_probe(train_features, train_labels, device, seed)
    probe_accuracy = evaluate_probe(probe, test_features, test_labels, device)
    
    # Original classifier accuracy on the same features
    w_final, b_final = extract_classifier_parameters(model_final)
    
    with torch.no_grad():
        test_features_device = test_features.to(device)
        logits_original = test_features_device @ w_final.to(device).T + b_final.to(device)
        preds_original = torch.argmax(logits_original, dim=1)
        labels_device = test_labels.to(device)
        original_accuracy = (preds_original == labels_device).float().mean().item()
    
    # Compare classifier directions
    w_final_0 = w_final[0]
    w_final_1 = w_final[1]
    
    w_probe = probe.weight.detach().cpu()
    w_probe_0 = w_probe[0]
    w_probe_1 = w_probe[1]
    
    # Cosine similarities
    cos_sim_0 = F.cosine_similarity(w_final_0.unsqueeze(0), w_probe_0.unsqueeze(0)).item()
    cos_sim_1 = F.cosine_similarity(w_final_1.unsqueeze(0), w_probe_1.unsqueeze(0)).item()
    
    # Separation directions
    sep_final = w_final_1 - w_final_0
    sep_probe = w_probe_1 - w_probe_0
    cos_sim_sep = F.cosine_similarity(sep_final.unsqueeze(0), sep_probe.unsqueeze(0)).item()
    
    return {
        "seed": seed,
        "probe_accuracy": probe_accuracy,
        "original_classifier_accuracy": original_accuracy,
        "cos_sim_row_0": cos_sim_0,
        "cos_sim_row_1": cos_sim_1,
        "cos_sim_separation": cos_sim_sep,
    }


# ---------------------------------------------------------------------------
# Experiment 7: Later-task bias
# ---------------------------------------------------------------------------
def experiment_later_task_bias(
    checkpoint_data: Dict,
    seed: int,
    device: torch.device
) -> Dict:
    """Analyze whether final classifier favors later-task classes."""
    model_final = load_model_from_checkpoint(checkpoint_data, 5, device)
    
    tasks = setup_split_mnist(seed=seed)
    task1_loader = tasks[0]["test_loader"]
    
    all_logits = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in task1_loader:
            images = images.to(device)
            logits = model_final(images)
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    
    logits = torch.cat(all_logits)  # [N, 10]
    labels = torch.cat(all_labels)  # [N]
    
    # For each example, max logit among classes 0-1 and classes 2-9
    task1_max = logits[:, :2].max(dim=1)[0]
    later_max = logits[:, 2:].max(dim=1)[0]
    diff = later_max - task1_max
    
    results = {
        "seed": seed,
        "all_examples": {
            "mean_diff": diff.mean().item(),
            "median_diff": diff.median().item(),
            "percentage_later_greater": (diff > 0).float().mean().item() * 100,
        }
    }
    
    # Per true class
    for true_class in [0, 1]:
        mask = labels == true_class
        if mask.sum() > 0:
            diff_masked = diff[mask]
            results[f"true_class_{true_class}"] = {
                "mean_diff": diff_masked.mean().item(),
                "median_diff": diff_masked.median().item(),
                "percentage_later_greater": (diff_masked > 0).float().mean().item() * 100,
            }
    
    return results


# ---------------------------------------------------------------------------
# Feature extraction and probe (reused from diagnose_ewc_linear_probe.py)
# ---------------------------------------------------------------------------
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen features from model's feature extractor."""
    model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            flattened = images.view(images.size(0), -1)
            features = model.feature_extractor(flattened)
            all_features.append(features.cpu())
            all_labels.append(labels)
    
    return torch.cat(all_features), torch.cat(all_labels)


def train_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    seed: int,
) -> nn.Module:
    """Train a fresh linear probe on frozen features."""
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
    """Evaluate probe on frozen features."""
    probe.eval()
    with torch.no_grad():
        features = features.to(device)
        labels = labels.to(device)
        logits = probe(features)
        predictions = torch.argmax(logits, dim=1)
        correct = (predictions == labels).sum().item()
    return correct / len(labels)


# ---------------------------------------------------------------------------
# Aggregation and CSV saving
# ---------------------------------------------------------------------------
def save_results(seed_results: Dict[int, Dict]) -> None:
    """Save all diagnostic results to CSV files."""
    
    # Main summary CSV
    summary_file = os.path.join(RESULTS_DIR, "ewc_classifier_drift_diagnostic.csv")
    with open(summary_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed",
            "task1_mean_movement",
            "task1_mean_cosine",
            "task1_bias_movement",
            "row0_movement",
            "row0_cosine",
            "row1_movement",
            "row1_cosine",
            "final_task1_accuracy",
            "checkpoint1_task1_accuracy",
            "margin_checkpoint1",
            "margin_final",
            "percentage_later_classes",
            "probe_accuracy",
            "separation_cosine"
        ])
        
        for seed in SEEDS:
            r = seed_results[seed]
            writer.writerow([
                seed,
                r["task1_drift"]["task1_movement"]["mean_movement"],
                r["task1_drift"]["task1_movement"]["mean_cosine"],
                r["task1_drift"]["task1_movement"]["mean_bias_movement"],
                r["task1_drift"]["row0"]["l2_movement"],
                r["task1_drift"]["row0"]["cosine_similarity"],
                r["task1_drift"]["row1"]["l2_movement"],
                r["task1_drift"]["row1"]["cosine_similarity"],
                r["logits"]["acc_final"],
                r["logits"]["acc_t1"],
                r["logits"]["margin_t1_mean"],
                r["logits"]["margin_final_mean"],
                r["logits"]["final_percentage_later"],
                r["alignment"]["probe_accuracy"],
                r["alignment"]["cos_sim_separation"]
            ])
    
    print(f"Summary saved to: {summary_file}")
    
    # Task 1 transitions CSV
    transitions_file = os.path.join(RESULTS_DIR, "ewc_classifier_drift_transitions.csv")
    with open(transitions_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed", "transition", 
            "row0_movement", "row0_cosine",
            "row1_movement", "row1_cosine",
            "mean_movement", "mean_cosine",
            "mean_bias_movement"
        ])
        
        for seed in SEEDS:
            for trans in seed_results[seed]["task1_transitions"]["transitions"]:
                mov = trans["task1_movement"]
                writer.writerow([
                    seed,
                    trans["transition"],
                    mov["per_row"][0]["l2_movement"],
                    mov["per_row"][0]["cosine_similarity"],
                    mov["per_row"][1]["l2_movement"],
                    mov["per_row"][1]["cosine_similarity"],
                    mov["mean_movement"],
                    mov["mean_cosine"],
                    mov["mean_bias_movement"]
                ])
    
    print(f"Transitions saved to: {transitions_file}")
    
    # Post-learning drift CSV
    post_learning_file = os.path.join(RESULTS_DIR, "ewc_classifier_drift_post_learning.csv")
    with open(post_learning_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed", "task", "classes",
            "mean_movement", "mean_cosine", "mean_bias_movement"
        ])
        
        for seed in SEEDS:
            for task_id, mov in seed_results[seed]["post_learning_drift"]["tasks"].items():
                writer.writerow([
                    seed,
                    task_id,
                    str(mov["classes"]),
                    mov["mean_movement"],
                    mov["mean_cosine"],
                    mov["mean_bias_movement"]
                ])
    
    print(f"Post-learning drift saved to: {post_learning_file}")


# ---------------------------------------------------------------------------
# Main diagnostic function
# ---------------------------------------------------------------------------
def run_diagnosis() -> None:
    """Run the complete EWC classifier drift diagnostic."""
    print("\n" + "=" * 80)
    print("EWC CLASSIFIER DRIFT DIAGNOSTIC (CORRECTED)")
    print("=" * 80)
    print("READ-ONLY MODE: Loading saved checkpoints, no training or modification")
    print("=" * 80 + "\n")
    
    device = get_device()
    print(f"Device: {device}\n")
    
    # Verify lambda consistency
    lambdas = []
    for seed in SEEDS:
        data = load_ewc_checkpoint(seed)
        lambdas.append(data["lambda_ewc"])
    
    if len(set(lambdas)) != 1:
        raise ValueError(f"Inconsistent EWC lambda values: {lambdas}")
    lambda_ewc = lambdas[0]
    print(f"EWC lambda: {lambda_ewc}\n")
    
    seed_results = {}
    
    for seed in SEEDS:
        print("=" * 60)
        print(f"Seed {seed}")
        print("=" * 60)
        
        checkpoint_data = load_ewc_checkpoint(seed)
        
        # Run all experiments
        task1_drift = experiment_task1_drift(checkpoint_data, seed, device)
        task1_transitions = experiment_task1_transition_drift(checkpoint_data, seed, device)
        post_learning_drift = experiment_post_learning_drift(checkpoint_data, seed, device)
        logit_results = experiment_logit_analysis(checkpoint_data, seed, device)
        pred_dist_results = experiment_prediction_distribution(checkpoint_data, seed, device)
        alignment_results = experiment_classifier_alignment(checkpoint_data, seed, device)
        bias_results = experiment_later_task_bias(checkpoint_data, seed, device)
        
        seed_results[seed] = {
            "task1_drift": task1_drift,
            "task1_transitions": task1_transitions,
            "post_learning_drift": post_learning_drift,
            "logits": logit_results,
            "pred_dist": pred_dist_results,
            "alignment": alignment_results,
            "bias": bias_results,
        }
        
        # Print key results for this seed
        print(f"\nTASK 1 CLASSIFIER DRIFT (Checkpoint 1 -> Checkpoint 5):")
        print(f"  Row 0:")
        print(f"    L2 movement: {task1_drift['row0']['l2_movement']:.6f}")
        print(f"    Cosine similarity: {task1_drift['row0']['cosine_similarity']:.6f}")
        print(f"    Bias movement: {task1_drift['row0']['bias_movement']:.6f}")
        print(f"  Row 1:")
        print(f"    L2 movement: {task1_drift['row1']['l2_movement']:.6f}")
        print(f"    Cosine similarity: {task1_drift['row1']['cosine_similarity']:.6f}")
        print(f"    Bias movement: {task1_drift['row1']['bias_movement']:.6f}")
        print(f"  Mean movement: {task1_drift['task1_movement']['mean_movement']:.6f}")
        print(f"  Mean cosine: {task1_drift['task1_movement']['mean_cosine']:.6f}")
        
        print(f"\nTASK 1 TRANSITION DRIFT (when did Task 1 classifier change most?):")
        for trans in task1_transitions["transitions"]:
            mov = trans["task1_movement"]
            print(f"  {trans['transition']}: mean movement = {mov['mean_movement']:.6f}, mean cosine = {mov['mean_cosine']:.6f}")
        
        print(f"\nPOST-LEARNING DRIFT (task's first checkpoint -> final):")
        for task_id in [2, 3, 4]:
            mov = post_learning_drift["tasks"][task_id]
            print(f"  Task {task_id} (classes {mov['classes']}): mean movement = {mov['mean_movement']:.6f}, mean cosine = {mov['mean_cosine']:.6f}")
        
        print(f"\nTASK 1 ACCURACY:")
        print(f"  Checkpoint 1: {logit_results['acc_t1'] * 100:.2f}%")
        print(f"  Final:        {logit_results['acc_final'] * 100:.2f}%")
        
        print(f"\nFRESH PROBE:")
        print(f"  Accuracy: {alignment_results['probe_accuracy'] * 100:.2f}%")
        print(f"  Separation cosine: {alignment_results['cos_sim_separation']:.6f}")
        
        print(f"\nLATER-TASK BIAS:")
        print(f"  % Task 1 examples predicted as classes 2-9: {logit_results['final_percentage_later']:.2f}%")
        print()
    
    # Aggregate results
    print("=" * 60)
    print("THREE-SEED AGGREGATE RESULTS")
    print("=" * 60)
    
    agg_stats = {}
    metrics = [
        # Clean metric names - no "mean" in the name since we add _mean suffix
        ("task1_movement", "task1_drift", "task1_movement", "mean_movement"),
        ("task1_cosine", "task1_drift", "task1_movement", "mean_cosine"),
        ("task1_bias", "task1_drift", "task1_movement", "mean_bias_movement"),
        ("row0_movement", "task1_drift", "row0", "l2_movement"),
        ("row0_cosine", "task1_drift", "row0", "cosine_similarity"),
        ("row1_movement", "task1_drift", "row1", "l2_movement"),
        ("row1_cosine", "task1_drift", "row1", "cosine_similarity"),
        ("acc_final", "logits", None, "acc_final"),
        ("acc_t1", "logits", None, "acc_t1"),
        ("margin_t1", "logits", None, "margin_t1_mean"),
        ("margin_final", "logits", None, "margin_final_mean"),
        ("final_percentage_later", "logits", None, "final_percentage_later"),
        ("probe_accuracy", "alignment", None, "probe_accuracy"),
        ("cos_sim_separation", "alignment", None, "cos_sim_separation"),
    ]
    
    for metric_name, category, subkey, key in metrics:
        if subkey:
            values = [seed_results[seed][category][subkey][key] for seed in SEEDS]
        else:
            values = [seed_results[seed][category][key] for seed in SEEDS]
        agg_stats[f"{metric_name}_mean"] = statistics.mean(values)
        agg_stats[f"{metric_name}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        
        # Handle percentages vs fractions correctly
        if "accuracy" in metric_name:
            print(f"{metric_name}: {agg_stats[f'{metric_name}_mean'] * 100:.2f}% ± {agg_stats[f'{metric_name}_std'] * 100:.2f}%")
        elif "percentage" in metric_name:
            print(f"{metric_name}: {agg_stats[f'{metric_name}_mean']:.2f}% ± {agg_stats[f'{metric_name}_std']:.2f}%")
        else:
            print(f"{metric_name}: {agg_stats[f'{metric_name}_mean']:.6f} ± {agg_stats[f'{metric_name}_std']:.6f}")
    
    # Aggregate transition drift across seeds
    transition_means = {}
    for transition_idx in range(4):  # 4 transitions
        mov_vals = []
        for seed in SEEDS:
            mov = seed_results[seed]["task1_transitions"]["transitions"][transition_idx]["task1_movement"]["mean_movement"]
            mov_vals.append(mov)
        transition_name = seed_results[SEEDS[0]]["task1_transitions"]["transitions"][transition_idx]["transition"]
        transition_means[transition_name] = {
            "mean": statistics.mean(mov_vals),
            "std": statistics.stdev(mov_vals) if len(mov_vals) > 1 else 0.0,
        }
    
    print("\nTASK 1 TRANSITION DRIFT (aggregated across seeds):")
    for trans, stats in transition_means.items():
        print(f"  {trans}: mean movement = {stats['mean']:.6f} ± {stats['std']:.6f}")
    
    # Find transition with largest mean movement
    max_transition = max(transition_means.items(), key=lambda x: x[1]["mean"])
    print(f"\n  Largest mean transition: {max_transition[0]} (mean movement: {max_transition[1]['mean']:.6f})")
    
    # Final interpretation
    print("\n" + "=" * 60)
    print("RESEARCH INTERPRETATION")
    print("=" * 60)
    
    # Observations
    print("\nOBSERVED EVIDENCE:")
    print("-" * 40)
    
    # 1. Task 1 classifier drift - use clean metric names
    t1_move_mean = agg_stats["task1_movement_mean"]
    t1_cos_mean = agg_stats["task1_cosine_mean"]
    row0_move = agg_stats["row0_movement_mean"]
    row0_cos = agg_stats["row0_cosine_mean"]
    row1_move = agg_stats["row1_movement_mean"]
    row1_cos = agg_stats["row1_cosine_mean"]
    
    print(f"1. Task 1 classifier rows were trained at checkpoint 1.")
    print(f"   Their subsequent movement provides a meaningful measure of classifier drift.")
    print(f"2. Task 1 mean row movement: {t1_move_mean:.4f}")
    print(f"3. Task 1 mean cosine similarity: {t1_cos_mean:.4f}")
    print(f"   - Row 0 movement: {row0_move:.4f}, cosine: {row0_cos:.4f}")
    print(f"   - Row 1 movement: {row1_move:.4f}, cosine: {row1_cos:.4f}")
    
    # Diagnostic thresholds (not universal scientific standards)
    if t1_cos_mean < 0.5:
        print("   → For this diagnostic, cosine similarity below 0.5 indicates substantial directional change")
    elif t1_cos_mean < 0.8:
        print("   → For this diagnostic, cosine similarity between 0.5 and 0.8 indicates moderate directional change")
    else:
        print("   → For this diagnostic, cosine similarity above 0.8 indicates modest directional change")
    
    # 2. When did drift occur?
    print(f"\n4. Task 1 drift occurred primarily during:")
    print(f"   - {max_transition[0]} (mean movement: {max_transition[1]['mean']:.4f})")
    
    # 3. Logit margin - use clean metric names
    margin_t1 = agg_stats["margin_t1_mean"]
    margin_final = agg_stats["margin_final_mean"]
    print(f"5. Task 1 logit margin at checkpoint 1: {margin_t1:.4f}")
    print(f"6. Task 1 logit margin at final: {margin_final:.4f}")
    print(f"   → Margin change: {margin_final - margin_t1:.4f}")
    
    # 4. Later-task bias
    later_pct = agg_stats["final_percentage_later_mean"]
    print(f"7. % Task 1 examples predicted as later classes: {later_pct:.2f}%")
    if later_pct > 50:
        print("   → MAJORITY of Task 1 examples are misclassified as later-task classes")
    elif later_pct > 20:
        print("   → Substantial portion of Task 1 examples misclassified as later-task classes")
    else:
        print("   → Most Task 1 examples remain within classes 0-1")
    
    # 5. Feature information
    probe_acc = agg_stats["probe_accuracy_mean"]
    print(f"8. Fresh probe Task 1 accuracy: {probe_acc * 100:.2f}%")
    print("   → Task 1 information IS linearly recoverable from final features")
    
    # 6. Separation direction
    sep_cos = agg_stats["cos_sim_separation_mean"]
    print(f"9. Separation direction cosine: {sep_cos:.4f}")
    if sep_cos < 0.5:
        print("   → Original classifier's Task 1 separation direction differs substantially from fresh probe")
    elif sep_cos < 0.8:
        print("   → Original classifier's Task 1 separation direction differs moderately from fresh probe")
    else:
        print("   → Original classifier's Task 1 separation direction aligns well with fresh probe")
    
    # Conclusion
    print("\nCONCLUSION:")
    print("-" * 40)
    
    # Determine if substantial drift is observed
    substantial_drift = t1_cos_mean < 0.6 or later_pct > 20 or sep_cos < 0.6
    
    if substantial_drift:
        print("The evidence is consistent with substantial drift of the already-learned")
        print("Task 1 classifier parameters during subsequent task learning.")
        print()
        print("Specifically:")
        print(f"  • Task 1 classifier rows have drifted (mean cosine: {t1_cos_mean:.4f})")
        if later_pct > 20:
            print(f"  • {later_pct:.1f}% of Task 1 examples are assigned to later-task classes")
        if sep_cos < 0.6:
            print(f"  • The classifier's separation direction differs from optimal (cosine: {sep_cos:.4f})")
        print()
        print("Task 1 information remains linearly recoverable in the final representation")
        print(f"(~{probe_acc * 100:.1f}%), but the original 10-way classifier no longer maps")
        print("those representations to the correct Task 1 outputs.")
        print()
        print("This evidence is consistent with classifier-feature misalignment being")
        print("a major contributor to observed Task 1 forgetting.")
        print()
        print("However, we cannot conclude from this evidence alone that classifier")
        print("drift 'caused' forgetting.")
    else:
        print("The classifier shows modest drift and limited bias toward later tasks.")
        print("This suggests that while Task 1 information is recoverable from")
        print("features, the classifier's degradation may be more subtle than")
        print("simple drift or bias toward later classes.")
        print()
        print("The evidence does NOT clearly support the hypothesis that the")
        print("classifier is the primary locus of forgetting.")
    
    print("\nLIMITATIONS:")
    print("-" * 40)
    print("• This diagnostic measures parameter drift and logit behavior, not")
    print("  causal mechanisms of forgetting.")
    print("• Cosine similarity and movement metrics are descriptive, not")
    print("  explanatory.")
    print("• The fresh probe provides a reference for what an optimal Task 1")
    print("  classifier could achieve, but does not directly measure the original")
    print("  classifier's capacity.")
    print("• We cannot conclude from this evidence alone that classifier drift")
    print("  'caused' forgetting.")
    
    # Save results
    save_results(seed_results)
    print("\nDiagnostic complete.")


if __name__ == "__main__":
    run_diagnosis()