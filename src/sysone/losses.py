"""Proper scoring rules, distillation losses, and calibration metrics for Qwen4-Jev."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def distillation_kl_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """KL divergence `KL(teacher_probs || softmax(student_logits / T))`."""
    t = torch.as_tensor(temperature, dtype=student_logits.dtype, device=student_logits.device).clamp(min=1e-4)
    log_p_student = F.log_softmax(student_logits / t, dim=-1)
    p_teacher = teacher_probs.to(dtype=student_logits.dtype, device=student_logits.device)
    p_teacher = p_teacher / p_teacher.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean")


def brier_score_loss(
    student_probs: torch.Tensor,
    target_probs: torch.Tensor,
) -> torch.Tensor:
    """Mean squared probability error (proper scoring rule for calibration)."""
    target = target_probs.to(dtype=student_probs.dtype, device=student_probs.device)
    return ((student_probs - target) ** 2).mean()


def proposition_bce_loss(
    student_logits: torch.Tensor,
    target_probs: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Soft binary cross-entropy for independent binary propositions (`noul`)."""
    t = torch.as_tensor(temperature, dtype=student_logits.dtype, device=student_logits.device).clamp(min=1e-4)
    target = target_probs.to(dtype=student_logits.dtype, device=student_logits.device)
    return F.binary_cross_entropy_with_logits(student_logits / t, target)


def ordinal_emd_loss(
    student_probs: torch.Tensor,
    target_probs: torch.Tensor,
) -> torch.Tensor:
    """Squared Earth Mover's Distance (CDF L2 loss) for ordered `score` rubrics.

    Penalizes mispredictions proportionally to their ordinal distance along the scale.
    """
    target = target_probs.to(dtype=student_probs.dtype, device=student_probs.device)
    cdf_student = torch.cumsum(student_probs, dim=-1)
    cdf_target = torch.cumsum(target, dim=-1)
    return ((cdf_student - cdf_target) ** 2).mean()


def expected_calibration_error(
    probs_list: list[torch.Tensor],
    labels: list[int],
    n_bins: int = 15,
) -> float:
    """Compute top-1 Expected Calibration Error (ECE) over variable-K choice examples."""
    if not probs_list:
        return 0.0
    confidences = torch.tensor([float(p.max().item()) for p in probs_list], dtype=torch.float32)
    predictions = torch.tensor([int(p.argmax().item()) for p in probs_list], dtype=torch.long)
    targets = torch.tensor(labels, dtype=torch.long)
    accuracies = (predictions == targets).float()

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.tensor(0.0)
    total = float(len(labels))
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(in_bin.sum().item())
        if count > 0:
            avg_conf = confidences[in_bin].mean()
            avg_acc = accuracies[in_bin].mean()
            ece = ece + (count / total) * (avg_conf - avg_acc).abs()
    return float(ece.item())


def multiclass_nll(logits_list: list[torch.Tensor], labels: list[int], temperature: float = 1.0) -> float:
    """Average negative log-likelihood over variable-K choice examples."""
    if not logits_list:
        return 0.0
    total_nll = 0.0
    for logits, label in zip(logits_list, labels):
        scaled = logits.float() / max(temperature, 1e-4)
        log_probs = F.log_softmax(scaled, dim=-1)
        total_nll += float(-log_probs[label].item())
    return total_nll / len(logits_list)


def multiclass_brier(probs_list: list[torch.Tensor], labels: list[int]) -> float:
    """Average Brier score over variable-K choice examples with hard ground-truth labels."""
    if not probs_list:
        return 0.0
    total = 0.0
    for probs, label in zip(probs_list, labels):
        one_hot = torch.zeros_like(probs, dtype=torch.float32)
        one_hot[label] = 1.0
        total += float(((probs.float() - one_hot) ** 2).sum().item())
    return total / len(probs_list)
