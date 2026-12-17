"""End-to-end tests for Qwen4 -> Small Qwen distillation, calibration, evaluation, and reporting."""

from __future__ import annotations

from pathlib import Path

import torch

from sysone.calibrate import TemperatureCalibrator
from sysone.distill import (
    DecisionExample,
    DistillationConfig,
    JevDistillationTrainer,
    generate_teacher_targets,
    load_teacher_targets_jsonl,
)
from sysone.eval import evaluate_decision_model
from sysone.modeling import QwenJevForDecision
from sysone.reporting import StageReportWriter


def _make_sample_examples() -> list[DecisionExample]:
    return [
        DecisionExample(
            state="User says: My card was charged twice for the same invoice.",
            options=["billing_support", "code_execution", "weather_lookup"],
            label=0,
        ),
        DecisionExample(
            state="User says: Calculate the integral of x squared from 0 to 1.",
            options=["billing_support", "code_execution", "weather_lookup"],
            label=1,
        ),
        DecisionExample(
            state="User says: Will it rain in Tokyo tomorrow morning?",
            options=["billing_support", "code_execution", "weather_lookup"],
            label=2,
        ),
        DecisionExample(
            state="User says: Please refund my duplicate monthly subscription fee.",
            options=["billing_support", "code_execution", "weather_lookup"],
            label=0,
        ),
        DecisionExample(
            state="User says: Run this python script to sort a list of numbers.",
            options=["billing_support", "code_execution", "weather_lookup"],
            label=1,
        ),
        DecisionExample(
            state="User says: What is the forecast temperature in London tonight?",
            options=["billing_support", "code_execution", "weather_lookup"],
            label=2,
        ),
    ]


def test_end_to_end_qwen4_to_small_qwen_distillation_and_reports(
    tmp_path: Path,
    tiny_qwen4_multimodal,
    tiny_qwen3_student,
    tokenizer,
) -> None:
    examples = _make_sample_examples()
    writer = StageReportWriter(tmp_path / "reports")

    # Stage 1: Qwen4 Teacher Surgery
    teacher = QwenJevForDecision.from_model(tiny_qwen4_multimodal, tokenizer=tokenizer, zero_shot_init=True)
    writer.write_surgery_stage("stage_01_teacher_surgery", "Stage 1: Qwen4 Teacher Surgery", teacher.surgery_report.to_dict())

    # Stage 2: Qwen4 Teacher Soft-Labeling
    jsonl_path = tmp_path / "teacher_targets.jsonl"
    targets, label_report = generate_teacher_targets(teacher, examples, tokenizer, output_jsonl=jsonl_path)
    assert jsonl_path.exists()
    reloaded = load_teacher_targets_jsonl(jsonl_path)
    assert len(reloaded) == len(examples)
    writer.write_teacher_labeling_stage("stage_02_teacher_labeling", "Stage 2: Teacher Labeling", label_report.to_dict())

    # Stage 3: Small Qwen3 Student Surgery
    student = QwenJevForDecision.from_model(tiny_qwen3_student, tokenizer=tokenizer, zero_shot_init=True)
    writer.write_surgery_stage("stage_03_student_surgery", "Stage 3: Student Surgery", student.surgery_report.to_dict())

    # Stage 4: Head-Only Surgical Distillation
    trainer = JevDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(strategy="head_only", epochs=8, lr=2e-2, shuffle_options=True),
    )
    distill_report = trainer.train(reloaded)
    assert distill_report.final_loss < distill_report.initial_loss
    assert distill_report.final_kl < distill_report.initial_kl
    # Backbone must remain completely frozen in head_only mode
    assert all(not p.requires_grad for p in student.backbone.parameters())
    writer.write_distillation_stage("stage_04_distillation", "Stage 4: Distillation", distill_report.to_dict())

    # Stage 5: Post-Hoc Temperature Calibration
    calibrator = TemperatureCalibrator(max_iter=30)
    cal_report = calibrator.calibrate_model(student, examples, tokenizer=tokenizer)
    assert cal_report.nll_after <= cal_report.nll_before + 1e-4
    writer.write_calibration_stage("stage_05_calibration", "Stage 5: Calibration", cal_report.to_dict())

    # Stage 6: Evaluation & Master Report
    eval_teacher = evaluate_decision_model(teacher, examples, tokenizer, model_label="Qwen4-Jev (Teacher)")
    eval_student = evaluate_decision_model(
        student, examples, tokenizer, model_label="Small Qwen3-Jev (Distilled)", teacher_targets=reloaded
    )
    assert eval_student.invariance_flip_rate == 0.0
    assert eval_student.invariance_max_prob_drift < 1e-4

    writer.write_evaluation_stage(
        "stage_06_evaluation",
        "Stage 6: Evaluation",
        [eval_teacher.to_dict(), eval_student.to_dict()],
    )
    master = writer.write_master_report()
    assert master.exists()
    content = master.read_text(encoding="utf-8")
    assert "Stage 1: Qwen4 Teacher Surgery" in content
    assert "Stage 6: Evaluation" in content


def test_lora_distillation_strategy_activates_adapters_and_head(
    tiny_qwen4_causal,
    tiny_qwen3_student,
    tokenizer,
) -> None:
    examples = _make_sample_examples()[:3]
    teacher = QwenJevForDecision.from_model(tiny_qwen4_causal, tokenizer=tokenizer, zero_shot_init=True)
    targets, _ = generate_teacher_targets(teacher, examples, tokenizer)
    # Assign distinct soft teacher distributions to verify real LoRA distillation convergence
    sharp_probs = [[0.85, 0.10, 0.05], [0.05, 0.90, 0.05], [0.10, 0.10, 0.80]]
    for t, probs in zip(targets, sharp_probs):
        t.teacher_probs = probs
        t.teacher_chosen_index = int(torch.tensor(probs).argmax().item())

    student = QwenJevForDecision.from_model(tiny_qwen3_student, tokenizer=tokenizer, zero_shot_init=True)
    trainer = JevDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(strategy="lora", epochs=8, lr=5e-3, lora_r=4, lora_alpha=8),
    )
    report = trainer.train(targets)
    assert report.strategy == "lora"
    assert 0 < report.trainable_params < report.total_params
    assert report.final_loss < report.initial_loss


def test_temperature_calibrator_fixes_overconfident_logits() -> None:
    # Overconfident logits (too sharp -> high NLL and high ECE)
    logits_list = [
        torch.tensor([10.0, 0.0, 0.0]),
        torch.tensor([10.0, 0.0, 0.0]),
        torch.tensor([0.0, 10.0, 0.0]),
        torch.tensor([10.0, 0.0, 0.0]),  # wrong confident prediction
    ]
    labels = [0, 0, 1, 2]
    cal = TemperatureCalibrator(max_iter=50)
    t_opt, report = cal.fit_logits(logits_list, labels, initial_temperature=1.0)
    assert t_opt > 1.0
    assert report.nll_after < report.nll_before
