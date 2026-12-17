"""Tests for full TypeSafe Jev primitive support: Choice, Score, Noul, and Multi-Question bundles."""

from __future__ import annotations

import torch

from sysone import (
    ChoiceQuestion,
    DecisionExample,
    DistillationConfig,
    JevDistillationTrainer,
    NoulQuestion,
    QwenJevForDecision,
    ScoreQuestion,
    generate_teacher_targets,
)
from sysone.losses import ordinal_emd_loss


def test_qwen4_multi_question_bundle_matches_individual_calls(tiny_qwen4_causal, tokenizer) -> None:
    """Verify single-prefill `decide_questions` matches individual `choice`, `score`, `noul` calls on Qwen4."""
    jev_qwen4 = QwenJevForDecision.from_model(tiny_qwen4_causal, tokenizer=tokenizer, zero_shot_init=True)
    state = "Customer message: My running shoes arrived in the wrong size. Can I swap them for a size 10?"

    # Exact TypeSafe Jev JSON schema payload
    payload = {
        "ticket_routing": {
            "type": "choice",
            "instructions": "Which internal team should handle this ticket?",
            "criteria": {
                "support": "General customer service inquiries or order questions.",
                "logistics": "Returns, exchanges, shipping delays, or missing items.",
                "billing": "Refunds, incorrect charges, or payment issues.",
            },
        },
        "is_urgent": {
            "type": "noul",
            "instructions": "Does this message indicate an urgent time-sensitive issue?",
        },
        "severity_score": {
            "type": "score",
            "instructions": "Rate customer frustration level.",
            "criteria": ["low", "medium", "high", "critical"],
        },
    }

    bundled = jev_qwen4.decide_questions(state, payload, tokenizer=tokenizer)
    assert bundled.prefill_count == 1
    assert bundled.num_questions == 3
    assert bundled.num_total_branches == 3 + 1 + 4  # 8 branches in one pass

    # Compare against individual primitive calls
    r_choice = jev_qwen4.decide_choice(state, payload["ticket_routing"], tokenizer=tokenizer)
    r_noul = jev_qwen4.decide_noul(state, payload["is_urgent"], tokenizer=tokenizer)
    r_score = jev_qwen4.decide_score(state, payload["severity_score"], tokenizer=tokenizer)

    b_choice = bundled.results["ticket_routing"]
    b_noul = bundled.results["is_urgent"]
    b_score = bundled.results["severity_score"]

    assert b_choice.type == "choice"
    assert b_choice.choice == r_choice.choice
    assert abs(sum(b_choice.probabilities.values()) - 1.0) < 1e-5
    for k in r_choice.probabilities:
        assert abs(b_choice.probabilities[k] - r_choice.probabilities[k]) < 1e-5

    assert b_noul.type == "noul"
    assert 0.0 <= b_noul.noul <= 1.0
    assert abs(b_noul.noul - r_noul.noul) < 1e-5
    assert b_noul.value == r_noul.value

    assert b_score.type == "score"
    assert 0.0 <= b_score.score <= 1.0
    assert b_score.legend == {"low": 0.0, "medium": 0.333333, "high": 0.666667, "critical": 1.0}
    assert abs(b_score.score - r_score.score) < 1e-5


def test_score_custom_values_and_ordinal_emd_loss(tiny_qwen3_student, tokenizer) -> None:
    jev_qwen3 = QwenJevForDecision.from_model(tiny_qwen3_student, tokenizer=tokenizer, zero_shot_init=True)
    q = ScoreQuestion(
        instructions="Grade code quality on a 1-5 scale.",
        criteria=["poor", "fair", "good", "great", "excellent"],
        values=[1.0, 2.0, 3.0, 4.0, 5.0],
    )
    res = jev_qwen3.decide_score("def add(a, b): return a + b", q, tokenizer=tokenizer)
    assert 1.0 <= res.score <= 5.0
    assert res.legend["excellent"] == 5.0

    # Ordinal EMD penalizes distant errors more than adjacent errors
    target = torch.tensor([1.0, 0.0, 0.0, 0.0])
    near_pred = torch.tensor([0.0, 1.0, 0.0, 0.0])
    far_pred = torch.tensor([0.0, 0.0, 0.0, 1.0])
    assert float(ordinal_emd_loss(near_pred, target)) < float(ordinal_emd_loss(far_pred, target))


def test_mixed_primitive_distillation_choice_score_noul(tiny_qwen4_causal, tiny_qwen3_student, tokenizer) -> None:
    """Distill a mixed dataset of `choice`, `score`, and `noul` targets into Small Qwen3."""
    teacher = QwenJevForDecision.from_model(tiny_qwen4_causal, tokenizer=tokenizer, zero_shot_init=True)
    examples = [
        DecisionExample(
            state="User asks for an invoice refund.",
            options=["billing", "logistics", "support"],
            mode="choice",
        ),
        DecisionExample(
            state="User says: This is completely broken and urgent!",
            options=["low", "medium", "high", "critical"],
            mode="score",
        ),
        DecisionExample(
            state="Message includes a password and SSN.",
            options=["Does this contain sensitive PII?"],
            mode="noul",
        ),
    ]
    targets, _ = generate_teacher_targets(teacher, examples, tokenizer)
    # Give crisp target distributions to verify convergence across all 3 primitives
    targets[0].teacher_probs = [0.85, 0.10, 0.05]
    targets[1].teacher_probs = [0.05, 0.10, 0.25, 0.60]
    targets[2].teacher_probs = [0.92]

    student = QwenJevForDecision.from_model(tiny_qwen3_student, tokenizer=tokenizer, zero_shot_init=True)
    trainer = JevDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(strategy="head_only", epochs=12, lr=2e-2),
    )
    report = trainer.train(targets)
    assert report.final_loss < report.initial_loss
