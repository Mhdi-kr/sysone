"""Two-stage Qwen4 Teacher -> Small Qwen Student surgical distillation pipeline."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

from sysone.config import DecisionMode
from sysone.losses import (
    brier_score_loss,
    distillation_kl_loss,
    ordinal_emd_loss,
    proposition_bce_loss,
)
from sysone.modeling import QwenJevForDecision

TrainStrategy = Literal["head_only", "lora", "full"]


@dataclass
class DecisionExample:
    """Single `(state, options)` decision instance (label optional for unlabeled distillation)."""

    state: str
    options: list[str]
    label: int | None = None
    mode: DecisionMode = "choice"
    example_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TeacherSoftTarget:
    """Soft probability target emitted by the zero-shot Qwen4-Jev teacher."""

    state: str
    options: list[str]
    teacher_probs: list[float]
    teacher_logits: list[float]
    teacher_chosen_index: int
    teacher_confidence: float
    teacher_entropy: float
    mode: DecisionMode = "choice"
    label: int | None = None
    example_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TeacherSoftTarget:
        return cls(**data)


@dataclass
class TeacherLabelingReport:
    """Stage report for Qwen4-Jev zero-shot teacher soft-label generation."""

    num_examples: int
    total_time_sec: float
    avg_latency_ms: float
    throughput_examples_per_sec: float
    mean_confidence: float
    mean_entropy: float
    teacher_accuracy_on_labeled: float | None
    output_jsonl: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpochMetrics:
    epoch: int
    total_loss: float
    kl_loss: float
    brier_loss: float
    teacher_agreement: float
    student_accuracy: float | None
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DistillationConfig:
    strategy: TrainStrategy = "head_only"
    epochs: int = 15
    lr: float = 5e-4
    weight_decay: float = 5e-2
    brier_weight: float = 0.25
    ordinal_emd_weight: float = 0.25
    prior_anchor_weight: float = 0.05
    label_loss_weight: float = 0.0
    distill_temperature: float = 1.0
    shuffle_options: bool = True
    max_grad_norm: float = 1.0
    cache_frozen_features: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    max_teacher_entropy: float | None = None
    seed: int = 42


@dataclass
class DistillationReport:
    """Stage report for Small-Qwen surgical distillation."""

    strategy: str
    trainable_params: int
    total_params: int
    trainable_pct: float
    epochs: int
    best_epoch: int
    initial_loss: float
    final_loss: float
    initial_kl: float
    final_kl: float
    initial_teacher_agreement: float
    final_teacher_agreement: float
    total_time_sec: float
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_teacher_targets_jsonl(targets: list[TeacherSoftTarget], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in targets:
            f.write(json.dumps(item.to_dict()) + "\n")
    return out


def load_teacher_targets_jsonl(path: str | Path) -> list[TeacherSoftTarget]:
    items: list[TeacherSoftTarget] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(TeacherSoftTarget.from_dict(json.loads(line)))
    return items


@torch.no_grad()
def generate_teacher_targets(
    teacher: QwenJevForDecision,
    examples: list[DecisionExample],
    tokenizer: Any,
    output_jsonl: str | Path | None = None,
) -> tuple[list[TeacherSoftTarget], TeacherLabelingReport]:
    """Stage 1: Run zero-shot Qwen4-Jev teacher in single-pass mode to produce soft targets."""
    teacher.eval()
    targets: list[TeacherSoftTarget] = []
    t0 = time.perf_counter()

    labeled_total = 0
    labeled_correct = 0

    for idx, ex in enumerate(examples):
        out = teacher.decide(ex.state, ex.options, tokenizer=tokenizer, mode=ex.mode)
        target = TeacherSoftTarget(
            state=ex.state,
            options=list(ex.options),
            teacher_probs=[float(v) for v in out.probabilities.tolist()],
            teacher_logits=[float(v) for v in out.logits.tolist()],
            teacher_chosen_index=out.chosen_index,
            teacher_confidence=out.confidence,
            teacher_entropy=out.entropy,
            mode=ex.mode,
            label=ex.label,
            example_id=ex.example_id or f"ex_{idx:04d}",
        )
        targets.append(target)
        if ex.label is not None:
            labeled_total += 1
            if out.chosen_index == ex.label:
                labeled_correct += 1

    elapsed = max(time.perf_counter() - t0, 1e-9)
    n = len(targets)
    saved_path: str | None = None
    if output_jsonl is not None:
        saved_path = str(save_teacher_targets_jsonl(targets, output_jsonl))

    report = TeacherLabelingReport(
        num_examples=n,
        total_time_sec=round(elapsed, 4),
        avg_latency_ms=round((elapsed / max(n, 1)) * 1000.0, 3),
        throughput_examples_per_sec=round(n / elapsed, 2),
        mean_confidence=round(sum(t.teacher_confidence for t in targets) / max(n, 1), 4),
        mean_entropy=round(sum(t.teacher_entropy for t in targets) / max(n, 1), 4),
        teacher_accuracy_on_labeled=(
            round(labeled_correct / labeled_total, 4) if labeled_total > 0 else None
        ),
        output_jsonl=saved_path,
    )
    return targets, report


def _apply_training_strategy(student: QwenJevForDecision, config: DistillationConfig) -> None:
    """Configure frozen backbone, LoRA adapters, or full fine-tuning on the student."""
    if config.strategy == "head_only":
        student.freeze_backbone()
        return

    if config.strategy == "full":
        student.unfreeze_backbone()
        for p in student.jev_head.parameters():
            p.requires_grad = True
        return

    if config.strategy == "lora":
        from peft import LoraConfig, get_peft_model

        # Filter target modules to those actually present in the student backbone
        present_suffixes = {name.split(".")[-1] for name, _ in student.backbone.named_modules()}
        targets = [m for m in config.lora_target_modules if m in present_suffixes]
        if not targets:
            raise ValueError(
                f"None of lora_target_modules={config.lora_target_modules} found in student backbone."
            )
        lora_cfg = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=targets,
            bias="none",
        )
        student.backbone = get_peft_model(student.backbone, lora_cfg)
        if hasattr(student.backbone, "enable_input_require_grads"):
            student.backbone.enable_input_require_grads()
        if hasattr(student.backbone, "gradient_checkpointing_enable"):
            try:
                student.backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                student.backbone.gradient_checkpointing_enable()
        for p in student.jev_head.parameters():
            p.requires_grad = True
        return

    raise ValueError(f"Unsupported training strategy: {config.strategy!r}")


class JevDistillationTrainer:
    """Stage 2: Surgically distill Qwen4-Jev soft probability targets into a small Qwen-Jev."""

    def __init__(
        self,
        student: QwenJevForDecision,
        tokenizer: Any,
        config: DistillationConfig | None = None,
    ) -> None:
        self.student = student
        self.tokenizer = tokenizer
        self.config = config or DistillationConfig()
        _apply_training_strategy(self.student, self.config)

    @torch.no_grad()
    def _precompute_features(
        self,
        targets: list[TeacherSoftTarget],
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Extract frozen backbone `(state_h, opt_h, opt_mask)` once for fast head-only training."""
        self.student.eval()
        cached: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for item in targets:
            state_ids, opt_id_lists, pad_id = self.student.encode_decision_inputs(
                item.state, item.options, self.tokenizer
            )
            state_t = torch.tensor([state_ids], dtype=torch.long, device=self.student.device)
            if self.student.head_config.scoring_mode == "prefix_cache":
                s_h, o_h, o_m = self.student._forward_prefix_cache(state_t, opt_id_lists, pad_id)
            else:
                s_h, o_h, o_m = self.student._forward_masked_pack(state_t, opt_id_lists)
            cached.append((s_h.detach(), o_h.detach(), o_m.detach()))
        return cached

    def _compute_item_loss(
        self,
        logits: torch.Tensor,
        target_tensor: torch.Tensor,
        mode: DecisionMode,
        prior_w0: torch.Tensor | None,
        label: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if mode in ("choice", "score"):
            kl = distillation_kl_loss(
                logits.unsqueeze(0),
                target_tensor.unsqueeze(0),
                temperature=self.config.distill_temperature,
            )
            probs = self.student.jev_head.score_probabilities(logits, mode=mode)
            brier = brier_score_loss(probs, target_tensor)
            loss = kl + self.config.brier_weight * brier
            if mode == "score":
                loss = loss + self.config.ordinal_emd_weight * ordinal_emd_loss(probs, target_tensor)
            if label is not None and self.config.label_loss_weight > 0.0:
                ce_hard = torch.nn.functional.cross_entropy(
                    logits.unsqueeze(0),
                    torch.tensor([label], dtype=torch.long, device=logits.device),
                )
                loss = (1.0 - self.config.label_loss_weight) * loss + self.config.label_loss_weight * ce_hard
        else:
            kl = proposition_bce_loss(
                logits,
                target_tensor,
                temperature=self.config.distill_temperature,
            )
            probs = self.student.jev_head.score_probabilities(logits, mode="noul")
            brier = brier_score_loss(probs, target_tensor)
            loss = kl + self.config.brier_weight * brier
            if label is not None and self.config.label_loss_weight > 0.0:
                bce_hard = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    torch.tensor([float(label)], dtype=logits.dtype, device=logits.device),
                )
                loss = (1.0 - self.config.label_loss_weight) * loss + self.config.label_loss_weight * bce_hard

        if prior_w0 is not None and self.config.prior_anchor_weight > 0.0:
            anchor = ((self.student.jev_head.probe.weight - prior_w0) ** 2).mean()
            loss = loss + self.config.prior_anchor_weight * anchor
        return loss, kl, brier, probs

    @torch.no_grad()
    def _eval_cached_val(
        self,
        val_targets: list[TeacherSoftTarget],
        val_features: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None,
    ) -> float:
        self.student.eval()
        total_kl = 0.0
        for idx, item in enumerate(val_targets):
            if val_features is not None:
                s_h, o_h, o_m = val_features[idx]
                logits = self.student.jev_head(s_h, o_h, o_m)
            else:
                state_ids, opt_id_lists, pad_id = self.student.encode_decision_inputs(
                    item.state, item.options, self.tokenizer
                )
                logits = self.student.forward_decision(state_ids, opt_id_lists, pad_token_id=pad_id)
            target_t = torch.tensor(item.teacher_probs, dtype=logits.dtype, device=logits.device)
            if item.mode in ("choice", "score"):
                kl = distillation_kl_loss(logits.unsqueeze(0), target_t.unsqueeze(0))
            else:
                kl = proposition_bce_loss(logits, target_t)
            total_kl += float(kl.item())
        return total_kl / max(len(val_targets), 1)

    def train(
        self,
        targets: list[TeacherSoftTarget],
        val_targets: list[TeacherSoftTarget] | None = None,
    ) -> DistillationReport:
        if not targets:
            raise ValueError("Cannot train on an empty list of teacher targets.")

        if self.config.max_teacher_entropy is not None:
            filtered = [t for t in targets if t.teacher_entropy <= self.config.max_teacher_entropy]
            if filtered:
                targets = filtered

        rng = random.Random(self.config.seed)
        torch.manual_seed(self.config.seed)

        trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        total_param_count = sum(p.numel() for p in self.student.parameters())
        trainable_param_count = sum(p.numel() for p in trainable_params)

        # Snapshot zero-shot probe weight for L2 prior anchoring
        prior_w0 = self.student.jev_head.probe.weight.detach().clone()

        # Precompute frozen backbone features once in head_only mode for 10-50x speedup
        use_cache = self.config.strategy == "head_only" and self.config.cache_frozen_features
        cached_train = self._precompute_features(targets) if use_cache else None
        cached_val = (
            self._precompute_features(val_targets)
            if (use_cache and val_targets)
            else None
        )

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(self.config.epochs, 1),
            eta_min=self.config.lr * 0.05,
        )

        # Track best trainable state on validation set (starting from epoch 0 = zero-shot baseline)
        best_val_kl = (
            self._eval_cached_val(val_targets, cached_val) if val_targets else float("inf")
        )
        best_epoch = 0 if val_targets else self.config.epochs
        track_best = bool(val_targets and self.config.strategy in ("head_only", "lora"))
        best_trainable_state = (
            {
                name: p.detach().cpu().clone()
                for name, p in self.student.named_parameters()
                if p.requires_grad
            }
            if track_best
            else None
        )

        history: list[EpochMetrics] = []
        t_start = time.perf_counter()

        for epoch in range(1, self.config.epochs + 1):
            self.student.train()
            ep_t0 = time.perf_counter()
            order = list(range(len(targets)))
            rng.shuffle(order)

            sum_loss = 0.0
            sum_kl = 0.0
            sum_brier = 0.0
            agreements = 0
            labeled_total = 0
            labeled_correct = 0

            for step_num, idx in enumerate(order, start=1):
                item = targets[idx]
                options = list(item.options)
                t_probs = list(item.teacher_probs)
                label = item.label

                optimizer.zero_grad(set_to_none=True)

                if cached_train is not None:
                    s_h, o_h, o_m = cached_train[idx]
                    if self.config.shuffle_options and item.mode == "choice" and len(options) > 1:
                        perm = list(range(len(options)))
                        rng.shuffle(perm)
                        perm_t = torch.tensor(perm, dtype=torch.long, device=o_h.device)
                        o_h = o_h[perm_t]
                        o_m = o_m[perm_t]
                        t_probs = [t_probs[i] for i in perm]
                        if label is not None:
                            label = perm.index(label)
                    logits = self.student.jev_head(s_h, o_h, o_m)
                else:
                    if self.config.shuffle_options and item.mode == "choice" and len(options) > 1:
                        perm = list(range(len(options)))
                        rng.shuffle(perm)
                        options = [options[i] for i in perm]
                        t_probs = [t_probs[i] for i in perm]
                        if label is not None:
                            label = perm.index(label)
                    state_ids, opt_id_lists, pad_id = self.student.encode_decision_inputs(
                        item.state, options, self.tokenizer
                    )
                    logits = self.student.forward_decision(
                        state_ids=state_ids,
                        option_id_lists=opt_id_lists,
                        pad_token_id=pad_id,
                    )

                target_tensor = torch.tensor(t_probs, dtype=logits.dtype, device=logits.device)
                loss, kl, brier, probs = self._compute_item_loss(logits, target_tensor, item.mode, prior_w0, label=label)
                loss.backward()

                if self.config.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                optimizer.step()

                sum_loss += float(loss.item())
                sum_kl += float(kl.item())
                sum_brier += float(brier.item())

                pred_idx = int(torch.argmax(probs.detach()).item())
                teacher_idx = int(torch.argmax(target_tensor).item())
                if pred_idx == teacher_idx:
                    agreements += 1
                if label is not None:
                    labeled_total += 1
                    if pred_idx == label:
                        labeled_correct += 1

                if step_num % 20 == 0 and self.student.device.type == "mps":
                    torch.mps.empty_cache()

                if len(targets) >= 50 and (step_num % 25 == 0 or step_num == len(targets)):
                    elapsed_ep = max(time.perf_counter() - ep_t0, 1e-6)
                    sec_per_step = elapsed_ep / step_num
                    rem_steps = (len(targets) - step_num) + (self.config.epochs - epoch) * len(targets)
                    eta_min = (rem_steps * sec_per_step) / 60.0
                    print(
                        f"  [Epoch {epoch}/{self.config.epochs} | {step_num}/{len(targets)} | "
                        f"loss={sum_loss/step_num:.4f} | agree={agreements/step_num*100:.1f}% | "
                        f"{sec_per_step:.2f}s/ex | ETA {eta_min:.1f}m]",
                        flush=True,
                    )

            scheduler.step()

            if val_targets:
                val_kl = self._eval_cached_val(val_targets, cached_val)
                if val_kl < best_val_kl:
                    best_val_kl = val_kl
                    best_epoch = epoch
                    if best_trainable_state is not None:
                        best_trainable_state = {
                            name: p.detach().cpu().clone()
                            for name, p in self.student.named_parameters()
                            if p.requires_grad
                        }

            n = len(targets)
            ep_metrics = EpochMetrics(
                epoch=epoch,
                total_loss=round(sum_loss / n, 6),
                kl_loss=round(sum_kl / n, 6),
                brier_loss=round(sum_brier / n, 6),
                teacher_agreement=round(agreements / n, 4),
                student_accuracy=round(labeled_correct / labeled_total, 4) if labeled_total > 0 else None,
                duration_sec=round(time.perf_counter() - ep_t0, 4),
            )
            history.append(ep_metrics)
            print(
                f"  [Epoch {epoch}/{self.config.epochs}] loss={ep_metrics.total_loss:.4f} "
                f"kl={ep_metrics.kl_loss:.4f} agree={ep_metrics.teacher_agreement*100:.1f}% "
                f"acc={(ep_metrics.student_accuracy or 0)*100:.1f}% ({ep_metrics.duration_sec:.1f}s)",
                flush=True,
            )

        # Restore best validation trainable weights (head + LoRA adapters) if early stopping was active
        if best_trainable_state is not None:
            with torch.no_grad():
                for name, p in self.student.named_parameters():
                    if name in best_trainable_state:
                        p.copy_(best_trainable_state[name].to(device=p.device, dtype=p.dtype))

        total_elapsed = round(time.perf_counter() - t_start, 4)
        return DistillationReport(
            strategy=self.config.strategy,
            trainable_params=trainable_param_count,
            total_params=total_param_count,
            trainable_pct=round(trainable_param_count / max(total_param_count, 1) * 100.0, 4),
            epochs=self.config.epochs,
            best_epoch=best_epoch,
            initial_loss=history[0].total_loss,
            final_loss=history[-1].total_loss,
            initial_kl=history[0].kl_loss,
            final_kl=history[-1].kl_loss,
            initial_teacher_agreement=history[0].teacher_agreement,
            final_teacher_agreement=history[-1].teacher_agreement,
            total_time_sec=total_elapsed,
            history=[m.to_dict() for m in history],
        )
