"""Tests for SysOne v2 upgrades: multi-layer fusion, LoRA early-stopping + save, comparative teacher."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from sysone import (
    DecisionExample,
    DistillationConfig,
    OllamaSysOneTeacher,
    SysOneDistillationTrainer,
    SysOneForDecision,
    SysOneHeadConfig,
    generate_teacher_targets,
    verify_surgical_equivalence,
)


def test_multilayer_fusion_preserves_zeroshot_and_trains_layer_weights(tiny_qwen3_student, tokenizer) -> None:
    orig_copy = copy.deepcopy(tiny_qwen3_student)
    cfg = SysOneHeadConfig(hidden_size=32, head_dim=16, num_fusion_layers=2)
    student = SysOneForDecision.from_model(
        tiny_qwen3_student,
        tokenizer=tokenizer,
        head_config=cfg,
        zero_shot_init=True,
    )
    assert student.jev_head.layer_fusion_logits is not None
    assert student.jev_head.layer_fusion_logits.shape == (2,)

    # Step 0 should still closely match zero-shot lm_head[Yes] - lm_head[No]
    ex = DecisionExample(state="Classify intent.", options=["billing", "support", "weather"])
    eq = verify_surgical_equivalence(
        original_model=orig_copy,
        jev_model=student,
        example=ex,
        tokenizer=tokenizer,
        positive_token_id=student.surgery_report.positive_token_id,
        negative_token_id=student.surgery_report.negative_token_id,
    )
    assert eq["max_abs_diff"] < 1e-2

    # Gradients flow into layer_fusion_logits during distillation
    before_w = student.jev_head.layer_fusion_logits.detach().clone()
    targets, _ = generate_teacher_targets(student, [ex], tokenizer)
    targets[0].teacher_probs = [0.85, 0.10, 0.05]

    trainer = SysOneDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(strategy="lora", epochs=4, lr=1e-2, lora_r=4, lora_alpha=8),
    )
    report = trainer.train(targets, val_targets=targets)
    assert report.best_epoch >= 0
    assert not torch.equal(before_w, student.jev_head.layer_fusion_logits.detach())


def test_lora_save_pretrained_exports_adapter_and_head(tmp_path: Path, tiny_qwen3_student, tokenizer) -> None:
    student = SysOneForDecision.from_model(tiny_qwen3_student, tokenizer=tokenizer, zero_shot_init=True)
    ex = DecisionExample(state="Test routing.", options=["opt_a", "opt_b"])
    targets, _ = generate_teacher_targets(student, [ex], tokenizer)
    targets[0].teacher_probs = [0.9, 0.1]

    trainer = SysOneDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(strategy="lora", epochs=2, lr=5e-3, lora_r=4, lora_alpha=8),
    )
    trainer.train(targets, val_targets=targets)

    saved = student.save_pretrained(tmp_path / "v2_export", head_only=True)
    assert saved["head_weights"].exists()
    assert saved["decision_config"].exists()
    assert "lora_adapter" in saved and saved["lora_adapter"].exists()


def test_comparative_letter_logprob_extraction() -> None:
    fake_resp = {
        "logprobs": [
            {
                "top_logprobs": [
                    {"token": " B", "logprob": -0.2},
                    {"token": "A", "logprob": -1.8},
                    {"token": "C", "logprob": -3.1},
                ]
            }
        ]
    }
    lps = OllamaSysOneTeacher._extract_letter_logprobs(fake_resp, ["A", "B", "C", "D"])
    assert lps is not None
    assert lps[1] > lps[0] > lps[2] > lps[3]
