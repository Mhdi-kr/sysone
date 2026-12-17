"""Semantic capability, calibration, invariance, and latency evaluation for Qwen4-Jev."""

from __future__ import annotations

import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from sysone.distill import DecisionExample, TeacherSoftTarget
from sysone.losses import (
    distillation_kl_loss,
    expected_calibration_error,
    multiclass_brier,
    multiclass_nll,
)
from sysone.modeling import QwenJevForDecision


@dataclass
class SelectiveCoveragePoint:
    target_coverage: float
    actual_coverage: float
    num_handled: int
    accuracy: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelEvalReport:
    """Comprehensive evaluation report for a single Jev decision model."""

    model_label: str
    num_examples: int
    accuracy: float | None
    teacher_top1_agreement: float | None
    mean_kl_to_teacher: float | None
    nll: float | None
    brier_score: float | None
    ece: float | None
    mean_confidence: float
    mean_entropy: float
    p50_latency_ms: float
    p95_latency_ms: float
    invariance_flip_rate: float
    invariance_max_prob_drift: float
    selective_coverage: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def verify_surgical_equivalence(
    original_model: nn.Module,
    jev_model: QwenJevForDecision,
    example: DecisionExample,
    tokenizer: Any,
    positive_token_id: int,
    negative_token_id: int,
) -> dict[str, Any]:
    """Compare zero-shot Jev logits against original `lm_head[pos] - lm_head[neg]`."""
    original_model.eval()
    jev_model.eval()

    state_ids, opt_id_lists, pad_id = jev_model.encode_decision_inputs(
        example.state, example.options, tokenizer
    )
    jev_logits = jev_model.forward_decision(state_ids, opt_id_lists, pad_token_id=pad_id)

    orig_logits = []
    device = next(original_model.parameters()).device
    for opt_ids in opt_id_lists:
        full_ids = torch.tensor([state_ids + opt_ids], dtype=torch.long, device=device)
        out = original_model(input_ids=full_ids, use_cache=False)
        last_vocab_logits = out.logits[0, -1, :]
        diff = float((last_vocab_logits[positive_token_id] - last_vocab_logits[negative_token_id]).item())
        orig_logits.append(diff)

    orig_tensor = torch.tensor(orig_logits, dtype=torch.float32)
    jev_tensor = jev_logits.detach().cpu().float()
    max_abs_diff = float((orig_tensor - jev_tensor).abs().max().item())

    return {
        "original_lm_head_logits": [round(v, 6) for v in orig_logits],
        "jev_head_logits": [round(v, 6) for v in jev_tensor.tolist()],
        "max_abs_diff": max_abs_diff,
        "passed": max_abs_diff < 1e-4,
    }


@torch.no_grad()
def evaluate_decision_model(
    model: QwenJevForDecision,
    examples: list[DecisionExample],
    tokenizer: Any,
    model_label: str = "model",
    teacher_targets: list[TeacherSoftTarget] | None = None,
    invariance_sample_size: int = 8,
    coverage_levels: tuple[float, ...] = (0.5, 0.7, 0.85, 1.0),
    seed: int = 42,
) -> ModelEvalReport:
    """Evaluate semantic accuracy, teacher agreement, calibration, invariance, and latency."""
    model.eval()
    rng = random.Random(seed)

    logits_list: list[torch.Tensor] = []
    probs_list: list[torch.Tensor] = []
    labels: list[int] = []
    confidences: list[float] = []
    entropies: list[float] = []
    latencies_ms: list[float] = []

    teacher_agree = 0
    teacher_kl_sum = 0.0
    teacher_count = 0

    for idx, ex in enumerate(examples):
        t0 = time.perf_counter()
        out = model.decide(ex.state, ex.options, tokenizer=tokenizer, mode=ex.mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        logits_list.append(out.logits)
        probs_list.append(out.probabilities)
        confidences.append(out.confidence)
        entropies.append(out.entropy)

        if ex.label is not None:
            labels.append(ex.label)

        if teacher_targets is not None and idx < len(teacher_targets):
            t_item = teacher_targets[idx]
            teacher_count += 1
            pred_i = (
                (1 if float(out.probabilities[0].item()) >= 0.5 else 0)
                if (ex.mode in ("noul", "proposition") and out.probabilities.numel() == 1)
                else out.chosen_index
            )
            if pred_i == t_item.teacher_chosen_index:
                teacher_agree += 1
            t_probs = torch.tensor(t_item.teacher_probs, dtype=torch.float32)
            if ex.mode in ("noul", "proposition") and out.probabilities.numel() == 1:
                from sysone.losses import proposition_bce_loss
                kl_val = proposition_bce_loss(out.logits.float(), t_probs, temperature=out.temperature)
            else:
                kl_val = distillation_kl_loss(
                    out.logits.float().unsqueeze(0),
                    t_probs.unsqueeze(0),
                    temperature=out.temperature,
                )
            teacher_kl_sum += float(kl_val.item())

    # Ground-truth metrics (when labels are present)
    has_labels = len(labels) == len(examples) and len(labels) > 0
    is_binary_noul = has_labels and examples[0].mode in ("noul", "proposition") and probs_list[0].numel() == 1
    if has_labels and is_binary_noul:
        correct_flags = [(1 if float(p[0].item()) >= 0.5 else 0) == lbl for p, lbl in zip(probs_list, labels)]
        accuracy = round(sum(correct_flags) / len(labels), 4)
        brier = round(
            sum((float(p[0].item()) - float(lbl)) ** 2 for p, lbl in zip(probs_list, labels)) / len(labels),
            4,
        )
        nll = round(
            sum(
                float(
                    torch.nn.functional.binary_cross_entropy(
                        p.float().clamp(1e-6, 1.0 - 1e-6),
                        torch.tensor([float(lbl)]),
                    ).item()
                )
                for p, lbl in zip(probs_list, labels)
            )
            / len(labels),
            4,
        )
        ece = round(
            sum(abs(max(float(p[0].item()), 1.0 - float(p[0].item())) - (1.0 if ok else 0.0)) for p, ok in zip(probs_list, correct_flags))
            / len(labels),
            4,
        )
    elif has_labels:
        correct_flags = [int(p.argmax().item()) == lbl for p, lbl in zip(probs_list, labels)]
        accuracy = round(sum(correct_flags) / len(labels), 4)
        temp = float(model.jev_head.temperature.item())
        nll = round(multiclass_nll(logits_list, labels, temperature=temp), 4)
        brier = round(multiclass_brier(probs_list, labels), 4)
        ece = round(expected_calibration_error(probs_list, labels), 4)
    else:
        correct_flags = []
        accuracy = None
        nll = None
        brier = None
        ece = None

    # Selective routing / risk-coverage curve (handle highest-confidence items with Jev)
    selective_points: list[dict[str, Any]] = []
    if has_labels:
        ranked = sorted(zip(confidences, correct_flags), key=lambda x: x[0], reverse=True)
        total = len(ranked)
        for cov in coverage_levels:
            k = max(1, int(round(cov * total)))
            top_k = ranked[:k]
            acc_k = sum(1 for _, ok in top_k if ok) / k
            selective_points.append(
                SelectiveCoveragePoint(
                    target_coverage=cov,
                    actual_coverage=round(k / total, 4),
                    num_handled=k,
                    accuracy=round(acc_k, 4),
                ).to_dict()
            )

    # Choice-order invariance test on a sample of examples
    sample_indices = list(range(len(examples)))
    if len(sample_indices) > invariance_sample_size:
        sample_indices = rng.sample(sample_indices, invariance_sample_size)

    flips = 0
    max_drift = 0.0
    inv_checked = 0
    for idx in sample_indices:
        ex = examples[idx]
        if len(ex.options) < 2:
            continue
        inv_checked += 1
        perm = list(range(len(ex.options)))
        # Deterministic cyclic/reversed permutation to guarantee order changes
        perm = perm[1:] + perm[:1]
        perm_options = [ex.options[i] for i in perm]
        out_perm = model.decide(ex.state, perm_options, tokenizer=tokenizer, mode=ex.mode)

        # Map permuted probabilities back to original option order
        orig_probs = probs_list[idx]
        restored = torch.zeros_like(orig_probs)
        for new_pos, orig_pos in enumerate(perm):
            restored[orig_pos] = out_perm.probabilities[new_pos]

        drift = float((orig_probs - restored).abs().max().item())
        max_drift = max(max_drift, drift)
        if perm[out_perm.chosen_index] != int(orig_probs.argmax().item()):
            flips += 1

    sorted_lat = sorted(latencies_ms)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0

    return ModelEvalReport(
        model_label=model_label,
        num_examples=len(examples),
        accuracy=accuracy,
        teacher_top1_agreement=round(teacher_agree / teacher_count, 4) if teacher_count > 0 else None,
        mean_kl_to_teacher=round(teacher_kl_sum / teacher_count, 6) if teacher_count > 0 else None,
        nll=nll,
        brier_score=brier,
        ece=ece,
        mean_confidence=round(statistics.mean(confidences), 4) if confidences else 0.0,
        mean_entropy=round(statistics.mean(entropies), 4) if entropies else 0.0,
        p50_latency_ms=round(p50, 3),
        p95_latency_ms=round(p95, 3),
        invariance_flip_rate=round(flips / max(inv_checked, 1), 4),
        invariance_max_prob_drift=round(max_drift, 8),
        selective_coverage=selective_points,
    )
