"""
Continual Learning Project -- "Where Did the Knowledge Go?"
Coding Task: EWC (Elastic Weight Consolidation) -- DEBUG BUILD

This is the per-task-history EWC formulation with EXTRA diagnostic
instrumentation added to isolate a non-finite total_loss observed at
Task 3, Epoch 1, Batch 0. NO algorithmic changes have been made:
formulation, learning rate, lambda, batch size, epochs, model, and
optimizer are all unchanged from the corrected per-task-history version.

    L_EWC(theta) = sum_{k < t} 0.5 * sum_i F_{k,i} * (theta_i - theta*_{k,i})^2

Each previous task k keeps its OWN Fisher diagonal and OWN parameter
snapshot; nothing is merged/accumulated into a single dict.
"""

import copy
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import set_seed, setup_split_mnist
from model import MLP

print("EWC VERSION: PER-TASK HISTORY GRADIENT-DECOMPOSITION DEBUG BUILD")


# ---------------------------------------------------------------------------
# Fixed baseline hyperparameters (unchanged from baseline)
# ---------------------------------------------------------------------------
LEARNING_RATE = 0.01
MOMENTUM = 0.0
BATCH_SIZE = 64
EPOCHS_PER_TASK = 5

# ---------------------------------------------------------------------------
# EWC hyperparameter (experimental, unchanged per instruction)
# ---------------------------------------------------------------------------
DEFAULT_LAMBDA = 400.0


def get_device() -> torch.device:
    """Automatically select CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _check_task_labels(task: Dict) -> None:
    """
    Sanity check: confirm the task's training subset contains ONLY its
    intended two classes.
    """
    expected_classes = set(task["classes"])
    subset = task["train_subset"]
    actual_labels = set(subset.dataset.targets[subset.indices].tolist())
    assert actual_labels == expected_classes, (
        f"Task {task['task_id']} training data contains labels "
        f"{actual_labels}, expected only {expected_classes}."
    )
    print(f"Task {task['task_id']} -> labels {sorted(actual_labels)} (verified)")


# ---------------------------------------------------------------------------
# Fisher Information Estimation (unchanged)
# ---------------------------------------------------------------------------
def estimate_fisher(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Estimate diagonal Fisher information via per-sample squared gradients,
    averaged over samples: (1/N) * sum_i (grad L_i)^2.
    """
    model.eval()

    fisher = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher[name] = torch.zeros_like(param, device=param.device)

    num_samples = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            batch_size = images.size(0)

            for i in range(batch_size):
                single_image = images[i].unsqueeze(0)
                single_label = labels[i].unsqueeze(0)

                with torch.enable_grad():
                    logits = model(single_image)

                    assert logits.shape[1] == 10, (
                        f"Expected 10 output logits, got {logits.shape[1]}. "
                        "EWC Fisher estimation requires a 10-class classifier."
                    )

                    loss = nn.CrossEntropyLoss()(logits, single_label)

                    model.zero_grad()
                    loss.backward()

                    for name, param in model.named_parameters():
                        if param.requires_grad and param.grad is not None:
                            fisher[name] += param.grad.pow(2)

                num_samples += 1

    if num_samples > 0:
        for name in fisher:
            fisher[name] /= num_samples

    model.zero_grad(set_to_none=True)

    _verify_fisher(fisher, model)

    return fisher


def _verify_fisher(fisher: Dict[str, torch.Tensor], model: nn.Module) -> None:
    """Sanity checks on the estimated Fisher information."""
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert name in fisher, f"Parameter {name} missing from Fisher estimation."

    for name, f_value in fisher.items():
        param = dict(model.named_parameters())[name]
        assert f_value.shape == param.shape, (
            f"Fisher shape {f_value.shape} does not match "
            f"parameter shape {param.shape} for {name}."
        )

    for name, f_value in fisher.items():
        assert torch.isfinite(f_value).all(), f"Fisher contains non-finite values for {name}."
        assert (f_value >= 0).all(), f"Fisher contains negative values for {name}."

    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is None, "Model parameters have gradients after Fisher estimation."


def _print_fisher_diagnostics(
    fisher: Dict[str, torch.Tensor],
    param_snapshot: Dict[str, torch.Tensor],
    task_id: int,
) -> None:
    """Print Fisher and parameter-snapshot statistics for a single completed task."""
    print(f"  [DIAGNOSTIC] Fisher and Parameter Snapshot Statistics for Task {task_id}:")
    print(f"  {'Parameter Name':<40} {'Fisher Mean':>12} {'Fisher Max':>12} {'Has Nonzero':>12}")
    print(f"  {'-'*76}")

    for name, f_value in sorted(fisher.items()):
        fisher_mean = f_value.mean().item()
        fisher_max = f_value.max().item()
        has_nonzero = (f_value > 0).any().item()

        print(f"  {name:<40} {fisher_mean:>12.6e} {fisher_max:>12.6e} {str(has_nonzero):>12}")

        if name in param_snapshot:
            snap = param_snapshot[name]
            print(f"  {'  └─ Param snapshot':<40} {snap.mean().item():>12.6e} {snap.max().item():>12.6e}")

    print()


# ---------------------------------------------------------------------------
# NEW: full-precision loss diagnostics (items 1-3)
# ---------------------------------------------------------------------------
def _print_full_precision_loss_diagnostics(
    ce_loss: torch.Tensor,
    ewc_pen: torch.Tensor,
    lambda_ewc: float,
    total_loss: torch.Tensor,
    task_id: int,
    epoch: int,
    batch_idx: int,
) -> None:
    """
    Print full-precision values and per-component finiteness flags for the
    loss computation. Also dumps magnitude ranges if total_loss is
    non-finite, so we can see whether the blow-up happens in ewc_pen itself,
    in the lambda multiplication, or in the addition with ce_loss.
    """
    if batch_idx != 0:
        return

    ce_val = ce_loss.item()
    ewc_val = ewc_pen.item()
    lambda_ewc_val = lambda_ewc * ewc_val
    total_val = total_loss.item()

    ce_finite = torch.isfinite(ce_loss).item()
    ewc_finite = torch.isfinite(ewc_pen).item()
    lambda_ewc_tensor = torch.tensor(lambda_ewc_val, device=ewc_pen.device)
    lambda_ewc_finite = torch.isfinite(lambda_ewc_tensor).item()
    total_finite = torch.isfinite(total_loss).item()

    print(f"    [DEBUG-FULL] Task {task_id}, Epoch {epoch}, Batch {batch_idx}:")
    print(f"      ce_loss.item()                 = {ce_val!r}")
    print(f"      ewc_pen.item()                 = {ewc_val!r}")
    print(f"      lambda_ewc * ewc_pen.item()    = {lambda_ewc_val!r}")
    print(f"      loss.item()                    = {total_val!r}")
    print(f"      isfinite(ce_loss)              = {ce_finite}")
    print(f"      isfinite(ewc_pen)              = {ewc_finite}")
    print(f"      isfinite(lambda_ewc * ewc_pen) = {lambda_ewc_finite}")
    print(f"      isfinite(loss)                 = {total_finite}")

    if not total_finite:
        print(f"      [DEBUG-FULL] total_loss is NON-FINITE -- magnitude dump:")
        print(f"        abs(ewc_pen)              = {abs(ewc_val)!r}")
        print(f"        abs(lambda_ewc * ewc_pen) = {abs(lambda_ewc_val)!r}")
        print(f"        abs(ce_loss)              = {abs(ce_val)!r}")
        print(f"        abs(loss) [may be nan]    = {total_val!r}")


# ---------------------------------------------------------------------------
# NEW: deep per-contribution + structural debug for Task 3, Epoch 1, Batch 0
# (items 4, 5, 6, 7)
# ---------------------------------------------------------------------------
def _debug_task3_epoch1_batch0(
    model: nn.Module,
    fisher_history: List[Dict[str, torch.Tensor]],
    parameter_history: List[Dict[str, torch.Tensor]],
    history_task_ids: List[int],
    lambda_ewc: float,
    ce_loss: torch.Tensor,
    ewc_pen: torch.Tensor,
    total_loss: torch.Tensor,
) -> None:
    """
    Deep diagnostic dump specifically for Task 3 / Epoch 1 / Batch 0 -- the
    exact point where non-finite total_loss was first observed. Performs:

        (4) per-previous-task contribution breakdown at max precision
        (5) per-contribution Fisher/param-diff/finiteness/sign checks
        (6) dtype audit across every tensor involved
        (7) structural verification that this really is the per-task
            history formulation (no accumulated_fisher/accumulated_params
            dict driving the training penalty)
    """
    print("  " + "=" * 70)
    print("  [DEBUG-DEEP] Task 3, Epoch 1, Batch 0 -- full diagnostic dump")
    print("  " + "=" * 70)

    # --- Item 7: structural verification ---------------------------------
    print("  [DEBUG-DEEP] (7) Structural verification:")
    print(f"    type(fisher_history)      = {type(fisher_history)} "
          f"(is list: {isinstance(fisher_history, list)})")
    print(f"    type(parameter_history)   = {type(parameter_history)} "
          f"(is list: {isinstance(parameter_history, list)})")
    print(f"    len(fisher_history)       = {len(fisher_history)}")
    print(f"    len(parameter_history)    = {len(parameter_history)}")
    print(f"    history_task_ids          = {history_task_ids}")
    print(f"    NOTE: no 'accumulated_fisher' dict exists in this file's "
          f"training loop -- the penalty is computed exclusively via "
          f"compute_ewc_contributions() iterating fisher_history/"
          f"parameter_history pairwise.")
    assert isinstance(fisher_history, list), "fisher_history must be a list"
    assert isinstance(parameter_history, list), "parameter_history must be a list"
    assert len(fisher_history) == 2 and history_task_ids == [1, 2], (
        f"Expected exactly Task 1 and Task 2 in history entering Task 3, "
        f"got history_task_ids={history_task_ids}"
    )
    print(f"    Confirmed: entering Task 3 with exactly Task 1 and Task 2 "
          f"stored as SEPARATE history entries (not merged).\n")

    # --- Item 4: per-previous-task contribution breakdown -----------------
    contributions = compute_ewc_contributions(model, fisher_history, parameter_history)
    print("  [DEBUG-DEEP] (4) Per-previous-task contribution breakdown:")
    for tid, contrib in zip(history_task_ids, contributions):
        print(f"    Task {tid} contribution = {contrib.item()!r}")
    total_raw = sum(c.item() for c in contributions)
    print(f"    Total raw EWC (sum of above)     = {total_raw!r}")
    print(f"    lambda_ewc * total raw EWC       = {lambda_ewc * total_raw!r}")
    print(f"    ewc_pen.item() (as used in loss) = {ewc_pen.item()!r}")
    if abs(total_raw - ewc_pen.item()) > 1e-6 and not (
        torch.isnan(torch.tensor(total_raw)) and torch.isnan(ewc_pen)
    ):
        print(f"    [WARNING] Sum of individual contributions does NOT match "
              f"ewc_pen.item() used in the training loss -- these should be "
              f"identical since both come from compute_ewc_contributions().")
    print()

    # --- Item 5: per-contribution Fisher / param-diff / finiteness checks -
    print("  [DEBUG-DEEP] (5) Per-contribution component checks:")
    for tid, fisher, snapshot, contrib in zip(
        history_task_ids, fisher_history, parameter_history, contributions
    ):
        print(f"    -- Task {tid} --")
        fisher_finite = all(torch.isfinite(f).all().item() for f in fisher.values())
        fisher_max = max(f.max().item() for f in fisher.values())
        param_diff_max = 0.0
        for name, param in model.named_parameters():
            if name in snapshot:
                diff_max = (param - snapshot[name]).abs().max().item()
                param_diff_max = max(param_diff_max, diff_max)
        contrib_finite = torch.isfinite(contrib).item()
        contrib_nonneg = (contrib.item() >= 0.0) if contrib_finite else "N/A (non-finite)"

        print(f"      Fisher finite (all params)        = {fisher_finite}")
        print(f"      Fisher max (across all params)    = {fisher_max!r}")
        print(f"      |theta - theta*| max (all params) = {param_diff_max!r}")
        print(f"      contribution finite                = {contrib_finite}")
        print(f"      contribution nonnegative            = {contrib_nonneg}")
    print()

    # --- Item 6: dtype audit ----------------------------------------------
    print("  [DEBUG-DEEP] (6) Dtype audit:")
    sample_param = next(model.parameters())
    print(f"    model parameter dtype   = {sample_param.dtype}")
    for tid, fisher in zip(history_task_ids, fisher_history):
        sample_fisher = next(iter(fisher.values()))
        print(f"    Task {tid} Fisher dtype  = {sample_fisher.dtype}")
    for tid, snapshot in zip(history_task_ids, parameter_history):
        sample_snap = next(iter(snapshot.values()))
        print(f"    Task {tid} snapshot dtype = {sample_snap.dtype}")
    print(f"    ce_loss dtype            = {ce_loss.dtype}")
    print(f"    ewc_pen dtype            = {ewc_pen.dtype}")
    print(f"    total_loss dtype         = {total_loss.dtype}")
    print("  " + "=" * 70 + "\n")


# ---------------------------------------------------------------------------
# NEW: gradient decomposition + analytic-gradient verification
# (Task 3, Epoch 1, every batch)
# ---------------------------------------------------------------------------
def _debug_gradient_decomposition(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
    fisher_history: List[Dict[str, torch.Tensor]],
    parameter_history: List[Dict[str, torch.Tensor]],
    history_task_ids: List[int],
    lambda_ewc: float,
    optimizer: torch.optim.Optimizer,
    task_id: int,
    epoch: int,
    batch_idx: int,
) -> None:
    """
    Decompose the gradient into its CE-only and EWC-only components using
    FRESH, independent forward/backward passes (so the original
    logits/ce_loss/ewc_pen/loss tensors used by the real training step later
    in the loop are never touched or consumed by this function).

    Reports items 1, 2, 4, 5, 10, 11, 12 from the requested diagnostic list,
    plus an analytic-vs-autograd gradient check for the single largest EWC
    contribution, to directly test hypothesis A (implementation error) vs
    B/C/D (magnitude/dynamics issues).

    IMPORTANT: calls optimizer.zero_grad() at entry and exit, so the
    gradients used by the REAL training step (computed afterward in the
    caller) are unaffected by this diagnostic pass.
    """
    optimizer.zero_grad()

    # --- CE-only gradient (fresh forward/backward) ------------------------
    logits_diag = model(images)
    ce_loss_diag = criterion(logits_diag, labels)
    ce_loss_diag.backward()

    ce_grads = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    ce_grad_norm = torch.sqrt(sum((g.pow(2).sum() for g in ce_grads.values()))).item()
    ce_grad_max = max(g.abs().max().item() for g in ce_grads.values())

    optimizer.zero_grad()

    # --- EWC-only gradient (fresh, raw/unweighted -- i.e. grad of the
    # penalty BEFORE multiplying by lambda) ---------------------------------
    ewc_pen_diag = ewc_penalty(model, fisher_history, parameter_history)
    ewc_pen_diag.backward()

    ewc_grads_raw = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    ewc_grad_norm_raw = torch.sqrt(sum((g.pow(2).sum() for g in ewc_grads_raw.values()))).item()
    ewc_grad_max_raw = max(g.abs().max().item() for g in ewc_grads_raw.values())

    ewc_grad_norm_weighted = lambda_ewc * ewc_grad_norm_raw
    ewc_grad_max_weighted = lambda_ewc * ewc_grad_max_raw

    optimizer.zero_grad()

    print(f"  [DEBUG-GRAD] Task {task_id}, Epoch {epoch}, Batch {batch_idx} -- gradient decomposition:")
    print(f"    (1) CE-only gradient norm                 = {ce_grad_norm!r}")
    print(f"    (5) CE-only max |gradient|                = {ce_grad_max!r}")
    print(f"    (2) EWC-only gradient norm (raw, no lambda)      = {ewc_grad_norm_raw!r}")
    print(f"    (2) EWC-only gradient norm (weighted, x lambda)  = {ewc_grad_norm_weighted!r}")
    print(f"    (4) EWC-only max |gradient| (raw, no lambda)     = {ewc_grad_max_raw!r}")
    print(f"    (4) EWC-only max |gradient| (weighted, x lambda) = {ewc_grad_max_weighted!r}")

    # --- Items 10 & 11: per-(task, parameter) contribution and gradient
    # magnitude breakdown, computed directly from fisher_history /
    # parameter_history (no backward needed -- pure tensor arithmetic) -----
    rows = []  # (task_id, param_name, fisher_max, param_diff_max, contribution, grad_max_raw)
    for tid, fisher, snapshot in zip(history_task_ids, fisher_history, parameter_history):
        for name, param in model.named_parameters():
            if name in fisher and name in snapshot:
                f = fisher[name]
                diff = param.detach() - snapshot[name]
                contribution = (0.5 * torch.sum(f * diff.pow(2))).item()
                elementwise_grad = f * diff  # analytic grad of this task's term, unweighted
                grad_max = elementwise_grad.abs().max().item()
                rows.append((tid, name, f.max().item(), diff.abs().max().item(), contribution, grad_max))

    rows_by_contribution = sorted(rows, key=lambda r: r[4], reverse=True)
    rows_by_grad = sorted(rows, key=lambda r: r[5], reverse=True)

    print(f"    (10) Per-(task,parameter) EWC contribution, largest first:")
    for tid, name, f_max, diff_max, contrib, grad_max in rows_by_contribution:
        print(f"        Task {tid} | {name:<30} contribution={contrib:.6e}  "
              f"Fisher_max={f_max:.6e}  |diff|_max={diff_max:.6e}")

    print(f"    (11) Per-(task,parameter) EWC gradient magnitude, largest first:")
    for tid, name, f_max, diff_max, contrib, grad_max in rows_by_grad:
        print(f"        Task {tid} | {name:<30} max|F*(theta-theta*)|={grad_max:.6e}")

    # --- Item 12: deep dive on the single largest contribution -------------
    if rows_by_contribution:
        top_tid, top_name, top_f_max, top_diff_max, top_contrib, top_grad_max = rows_by_contribution[0]
        print(f"    (12) Largest EWC contribution -- deep dive:")
        print(f"        parameter name              = {top_name}")
        print(f"        from previous task           = {top_tid}")
        print(f"        Fisher max                   = {top_f_max!r}")
        print(f"        max |theta - theta*|         = {top_diff_max!r}")
        print(f"        sum(F*(theta-theta*)^2)      = {top_contrib!r} (this is 2x the 0.5-weighted contribution shown above; "
              f"contribution reported above already includes the 0.5 factor)")
        print(f"        max |F*(theta-theta*)|       = {top_grad_max!r}")

        # Autograd-reported raw EWC gradient for this specific tensor,
        # restricted to the contribution from history entry `top_tid` only.
        # We isolate it by recomputing compute_ewc_contributions() and
        # backpropagating ONLY that single task's contribution term.
        optimizer.zero_grad()
        idx = history_task_ids.index(top_tid)
        single_contrib = compute_ewc_contributions(
            model, [fisher_history[idx]], [parameter_history[idx]]
        )[0]
        single_contrib.backward()
        autograd_grad = dict(model.named_parameters())[top_name].grad.clone()
        optimizer.zero_grad()

        # Analytic closed-form gradient: F * (theta - theta*)
        f_tensor = fisher_history[idx][top_name]
        diff_tensor = dict(model.named_parameters())[top_name].detach() - parameter_history[idx][top_name]
        analytic_grad = f_tensor * diff_tensor

        max_abs_diff = (autograd_grad - analytic_grad).abs().max().item()
        print(f"        [ANALYTIC CHECK] max |autograd_grad - F*(theta-theta*)| = {max_abs_diff!r}")
        print(f"        [ANALYTIC CHECK] {'MATCH (implementation correct)' if max_abs_diff < 1e-4 else 'MISMATCH -- possible implementation error'}")

    print()


def _print_ewc_penalty_breakdown(
    model: nn.Module,
    fisher_history: List[Dict[str, torch.Tensor]],
    parameter_history: List[Dict[str, torch.Tensor]],
    history_task_ids: List[int],
    lambda_ewc: float,
    task_id: int,
) -> None:
    """Print the EWC penalty broken down by which previous task it came from."""
    if not fisher_history:
        print(f"  [DIAGNOSTIC] Task {task_id} has no EWC penalty (no previous tasks yet)")
        return

    contributions = compute_ewc_contributions(model, fisher_history, parameter_history)
    total_raw = sum(c.item() for c in contributions)

    print(f"  [DIAGNOSTIC] Task {task_id} EWC penalty breakdown:")
    print(f"    Lambda: {lambda_ewc}")
    for prev_task_id, contrib in zip(history_task_ids, contributions):
        print(f"      Previous Task {prev_task_id} contribution: {contrib.item():.10e}")
    print(f"    Total raw EWC:  {total_raw:.10e}")
    print(f"    Lambda * EWC:   {lambda_ewc * total_raw:.10e}")
    print()


def _check_finite_before_backward(
    ce_loss: torch.Tensor,
    ewc_penalty_raw: torch.Tensor,
    total_loss: torch.Tensor,
    model: nn.Module,
    task_id: int,
    epoch: int,
    batch_idx: int,
) -> None:
    """
    Check that all values are finite before calling loss.backward().

    NOTE: batch_idx is now included explicitly (and printed on failure).
    Previously the error message omitted batch_idx entirely, which made a
    failure on, e.g., batch 17 visually indistinguishable from a failure on
    batch 0 in the printed log -- especially since the full loss-value
    diagnostic print is gated to batch_idx == 0 only. Any failure NOT on
    batch 0 will show finite==True/False flags here with no matching
    "CE Loss (raw): ..." print above it, which is the smoking gun for
    "this error is not actually about the batch-0 values you can see".
    """
    ce_finite = torch.isfinite(ce_loss).item() if isinstance(ce_loss, torch.Tensor) else True
    ewc_finite = torch.isfinite(ewc_penalty_raw).item() if isinstance(ewc_penalty_raw, torch.Tensor) else True
    total_finite = torch.isfinite(total_loss).item() if isinstance(total_loss, torch.Tensor) else True
    params_finite = all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad)

    if not (ce_finite and ewc_finite and total_finite and params_finite):
        print(f"  [ERROR] Non-finite values detected before backward in "
              f"Task {task_id}, Epoch {epoch}, Batch {batch_idx}:")
        print(f"    CE Loss finite: {ce_finite}")
        print(f"    EWC Penalty finite: {ewc_finite}")
        print(f"    Total Loss finite: {total_finite}")
        print(f"    Model parameters finite: {params_finite}")
        print(f"    ce_loss.item()  = {ce_loss.item()!r}")
        print(f"    ewc_pen.item()  = {ewc_penalty_raw.item()!r}")
        print(f"    loss.item()     = {total_loss.item()!r}")
        raise RuntimeError(
            f"Non-finite loss before backward pass "
            f"(Task {task_id}, Epoch {epoch}, Batch {batch_idx})"
        )


def _compute_gradient_norm(
    model: nn.Module,
    task_id: int,
    epoch: int,
    batch_idx: int,
) -> Tuple[float, float]:
    """Compute total gradient norm and max absolute gradient; raises if non-finite."""
    total_norm = 0.0
    max_grad = 0.0
    has_nonfinite = False
    nonfinite_details = []

    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad = param.grad

            if not torch.isfinite(grad).all():
                has_nonfinite = True
                num_nan = (~torch.isfinite(grad) & torch.isnan(grad)).sum().item()
                num_inf = (~torch.isfinite(grad) & torch.isinf(grad)).sum().item()
                finite_mask = torch.isfinite(grad)
                max_finite = grad[finite_mask].abs().max().item() if finite_mask.any() else None
                nonfinite_details.append({
                    "name": name, "num_nan": num_nan, "num_inf": num_inf, "max_finite": max_finite,
                })

            if torch.isfinite(grad).all():
                grad_norm = grad.norm().item()
                max_param_grad = grad.abs().max().item()
                total_norm += grad_norm ** 2
                max_grad = max(max_grad, max_param_grad)

    total_norm = total_norm ** 0.5

    if has_nonfinite:
        print(f"  [ERROR] Non-finite gradients detected in Task {task_id}, Epoch {epoch}, Batch {batch_idx}:")
        for detail in nonfinite_details:
            print(f"    {detail['name']}:")
            print(f"      NaN values: {detail['num_nan']}")
            print(f"      Inf values: {detail['num_inf']}")
            if detail["max_finite"] is not None:
                print(f"      Max finite gradient: {detail['max_finite']:.10e}")
            else:
                print(f"      Max finite gradient: None (all non-finite)")
        raise RuntimeError(f"Non-finite gradients in Task {task_id}, Epoch {epoch}, Batch {batch_idx}")

    return total_norm, max_grad


def _check_finite_after_step(
    model: nn.Module,
    task_id: int,
    epoch: int,
    batch_idx: int,
) -> None:
    """Verify all model parameters are finite after optimizer.step()."""
    for name, param in model.named_parameters():
        if param.requires_grad:
            if not torch.isfinite(param).all():
                finite_mask = torch.isfinite(param)
                num_nonfinite = (~finite_mask).sum().item()
                num_nan = torch.isnan(param).sum().item()
                num_inf = torch.isinf(param).sum().item()

                print(f"  [ERROR] Parameter became non-finite in Task {task_id}, Epoch {epoch}, Batch {batch_idx}:")
                print(f"    Parameter name: {name}")
                print(f"    Parameter shape: {param.shape}")
                print(f"    Total non-finite values: {num_nonfinite}")
                print(f"    NaN values: {num_nan}")
                print(f"    Inf values: {num_inf}")
                print(f"    Sample non-finite indices: {torch.where(~finite_mask)}")
                raise RuntimeError(f"Parameter {name} became non-finite in Task {task_id}, Epoch {epoch}, Batch {batch_idx}")


# ---------------------------------------------------------------------------
# EWC Penalty Calculation (per-task history formulation, unchanged math)
# ---------------------------------------------------------------------------
def compute_ewc_contributions(
    model: nn.Module,
    fisher_history: List[Dict[str, torch.Tensor]],
    parameter_history: List[Dict[str, torch.Tensor]],
) -> List[torch.Tensor]:
    """
    Compute the RAW (lambda-free) EWC penalty contributed by EACH previous
    task individually: contribution_k = 0.5 * sum_i F_{k,i} * (theta_i - theta*_{k,i})^2
    """
    device = next(model.parameters()).device
    contributions = []

    for fisher, snapshot in zip(fisher_history, parameter_history):
        contrib = torch.tensor(0.0, device=device)
        for name, param in model.named_parameters():
            if name in fisher and name in snapshot:
                contrib = contrib + 0.5 * torch.sum(fisher[name] * (param - snapshot[name]).pow(2))
        contributions.append(contrib)

    return contributions


def ewc_penalty(
    model: nn.Module,
    fisher_history: List[Dict[str, torch.Tensor]],
    parameter_history: List[Dict[str, torch.Tensor]],
) -> torch.Tensor:
    """Total EWC penalty across ALL previous tasks (sum of independent contributions)."""
    if not fisher_history:
        return torch.tensor(0.0, device=next(model.parameters()).device)

    contributions = compute_ewc_contributions(model, fisher_history, parameter_history)
    total = contributions[0]
    for c in contributions[1:]:
        total = total + c
    return total


# ---------------------------------------------------------------------------
# EWC Training
# ---------------------------------------------------------------------------
def train_ewc(
    seed: int = 42,
    batch_size: int = BATCH_SIZE,
    tasks: Optional[List[Dict]] = None,
    lambda_ewc: float = DEFAULT_LAMBDA,
) -> Dict:
    """Train ONE MLP sequentially over all five Split-MNIST tasks using EWC (debug build)."""
    print("EWC VERSION: PER-TASK HISTORY GRADIENT-DECOMPOSITION DEBUG BUILD (train_ewc entry point)")

    set_seed(seed)

    if tasks is None:
        tasks = setup_split_mnist(seed=seed, batch_size=batch_size)

    device = get_device()
    print(f"Seed: {seed}")
    print(f"Device: {device}")
    print(f"EWC lambda: {lambda_ewc}\n")

    model = MLP().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    criterion = nn.CrossEntropyLoss()

    fisher_history: List[Dict[str, torch.Tensor]] = []
    parameter_history: List[Dict[str, torch.Tensor]] = []
    history_task_ids: List[int] = []

    checkpoints: Dict[int, Dict[str, torch.Tensor]] = {}

    for task in tasks:
        task_id = task["task_id"]
        print(f"Task {task_id}/{len(tasks)}")

        _check_task_labels(task)

        if fisher_history:
            _print_ewc_penalty_breakdown(
                model, fisher_history, parameter_history, history_task_ids, lambda_ewc, task_id
            )

        model.train()
        for epoch in range(1, EPOCHS_PER_TASK + 1):
            running_loss = 0.0
            running_ce_loss = 0.0
            running_ewc_loss = 0.0
            num_batches = 0

            for batch_idx, (images, labels) in enumerate(task["train_loader"]):
                images, labels = images.to(device), labels.to(device)

                optimizer.zero_grad()

                logits = model(images)
                ce_loss = criterion(logits, labels)

                if fisher_history:
                    ewc_pen = ewc_penalty(model, fisher_history, parameter_history)
                    loss = ce_loss + lambda_ewc * ewc_pen
                else:
                    ewc_pen = torch.tensor(0.0, device=device)
                    loss = ce_loss

                # NEW: full-precision diagnostics (items 1-3)
                _print_full_precision_loss_diagnostics(
                    ce_loss, ewc_pen, lambda_ewc, loss, task_id, epoch, batch_idx
                )

                # NEW: deep dump specifically for Task 3, Epoch 1, Batch 0 (items 4-7)
                if task_id == 3 and epoch == 1 and batch_idx == 0:
                    _debug_task3_epoch1_batch0(
                        model, fisher_history, parameter_history, history_task_ids,
                        lambda_ewc, ce_loss, ewc_pen, loss,
                    )

                # NEW: TRACE markers -- run for EVERY batch of Task 3, Epoch 1
                # (not just batch 0). We do not yet know which batch actually
                # fails; the previous debug build only printed full loss
                # values on batch 0, so a failure on any other batch showed
                # up with no matching printed values above it. Tracing every
                # batch here, with batch_idx explicit, removes that gap.
                trace_this_batch = (task_id == 3 and epoch == 1)

                # NEW: full CE-vs-EWC gradient decomposition + analytic
                # gradient check, for every batch of Task 3, Epoch 1.
                if trace_this_batch and fisher_history:
                    _debug_gradient_decomposition(
                        model, images, labels, criterion,
                        fisher_history, parameter_history, history_task_ids,
                        lambda_ewc, optimizer, task_id, epoch, batch_idx,
                    )

                if trace_this_batch:
                    print(f"[TRACE] Batch {batch_idx} -- loss repr:", repr(loss))
                    print(f"[TRACE] Batch {batch_idx} -- loss item:", loss.item())
                    print(f"[TRACE] Batch {batch_idx} -- loss dtype:", loss.dtype)
                    print(f"[TRACE] Batch {batch_idx} -- loss device:", loss.device)
                    print(f"[TRACE] Batch {batch_idx} -- ce repr:", repr(ce_loss))
                    print(f"[TRACE] Batch {batch_idx} -- ewc repr:", repr(ewc_pen))
                    print(f"[TRACE] Batch {batch_idx} -- lambda*ewc repr:", repr(lambda_ewc * ewc_pen))
                    print(f"[TRACE] Batch {batch_idx} -- isfinite loss:", torch.isfinite(loss).item())
                    print(f"[TRACE] Batch {batch_idx} -- ABOUT TO CALL FINITE CHECK")

                _check_finite_before_backward(ce_loss, ewc_pen, loss, model, task_id, epoch, batch_idx)

                if trace_this_batch:
                    print(f"[TRACE] Batch {batch_idx} -- FINITE CHECK RETURNED")
                    print(f"[TRACE] Batch {batch_idx} -- ABOUT TO CALL BACKWARD")

                loss.backward()

                if trace_this_batch:
                    print(f"[TRACE] Batch {batch_idx} -- BACKWARD RETURNED")

                grad_norm, max_grad = _compute_gradient_norm(model, task_id, epoch, batch_idx)
                if batch_idx == 0 or trace_this_batch:
                    print(f"    [DIAGNOSTIC] Batch {batch_idx} -- Gradient Norms after backward (REAL combined loss):")
                    print(f"      (3) Total gradient norm: {grad_norm!r}")
                    print(f"      (6) Max absolute gradient: {max_grad!r}")
                    print()

                # NEW: items 7-9 -- parameter magnitudes before/after step
                theta_before = None
                if trace_this_batch:
                    theta_before = {
                        name: param.detach().clone()
                        for name, param in model.named_parameters()
                        if param.requires_grad
                    }

                optimizer.step()

                if trace_this_batch and theta_before is not None:
                    max_abs_before = max(t.abs().max().item() for t in theta_before.values())
                    max_abs_after = max(
                        param.detach().abs().max().item()
                        for name, param in model.named_parameters() if param.requires_grad
                    )
                    max_update = max(
                        (param.detach() - theta_before[name]).abs().max().item()
                        for name, param in model.named_parameters()
                        if param.requires_grad and name in theta_before
                    )
                    print(f"    [DEBUG-PARAM] Batch {batch_idx}:")
                    print(f"      (7) max |theta| BEFORE step = {max_abs_before!r}")
                    print(f"      (8) max |theta| AFTER step  = {max_abs_after!r}")
                    print(f"      (9) max |theta_after - theta_before| = {max_update!r}")
                    print()

                _check_finite_after_step(model, task_id, epoch, batch_idx)

                running_loss += loss.item()
                running_ce_loss += ce_loss.item()
                running_ewc_loss += ewc_pen.item() if isinstance(ewc_pen, torch.Tensor) else ewc_pen
                num_batches += 1

            avg_loss = running_loss / max(num_batches, 1)
            avg_ce = running_ce_loss / max(num_batches, 1)
            avg_ewc = running_ewc_loss / max(num_batches, 1)
            print(f"  Epoch {epoch}/{EPOCHS_PER_TASK} - loss: {avg_loss:.4f} "
                  f"(CE: {avg_ce:.4f}, EWC: {avg_ewc:.4f})")

        print(f"  Estimating Fisher for Task {task_id}...")
        task_fisher = estimate_fisher(model, task["train_loader"], device)

        with torch.no_grad():
            task_param_snapshot = {
                name: param.clone().detach()
                for name, param in model.named_parameters()
                if param.requires_grad
            }

        _print_fisher_diagnostics(task_fisher, task_param_snapshot, task_id)

        fisher_history.append(task_fisher)
        parameter_history.append(task_param_snapshot)
        history_task_ids.append(task_id)

        print(f"  [DIAGNOSTIC] History after Task {task_id}:")
        print(f"    Tasks with stored Fisher/snapshot: {history_task_ids}")
        for tid, fisher in zip(history_task_ids, fisher_history):
            all_fisher_concat = torch.cat([f.flatten() for f in fisher.values()])
            print(f"      Task {tid}: Fisher mean={all_fisher_concat.mean().item():.6e}, "
                  f"max={all_fisher_concat.max().item():.6e}")
        print()

        checkpoints[task_id] = copy.deepcopy(model.state_dict())
        print(f"  Checkpoint saved for Task {task_id}\n")
    result = {
        "model": model,
        "checkpoints": checkpoints,
        "seed": seed,
        "fisher_history": fisher_history,
        "parameter_history": parameter_history,
        "history_task_ids": history_task_ids,
        "lambda_ewc": lambda_ewc,
    }
    os.makedirs("results", exist_ok=True)

    torch.save(
    {
        "checkpoints": checkpoints,
        "fisher_history": fisher_history,
        "parameter_history": parameter_history,
        "history_task_ids": history_task_ids,
        "lambda_ewc": lambda_ewc,
        "seed": seed,
    },
    f"results/ewc_checkpoints_seed_{seed}.pt",
)



    return result


if __name__ == "__main__":
    print("=" * 60)
    print("EWC QUICK TEST (debug build)")
    print("=" * 60)
    print()

    result = train_ewc(seed=42, lambda_ewc=DEFAULT_LAMBDA)

    print("=" * 60)
    print("EWC quick test complete.")
    print("=" * 60)
    print(f"Checkpoints produced for tasks: {sorted(result['checkpoints'].keys())}")
    print(f"EWC lambda used: {result['lambda_ewc']}")
    print(f"Tasks with stored history: {result['history_task_ids']}")