"""Tests for dead-simple domain adoption (JSONL/CSV loading, label parsing, supervised targets)."""

from __future__ import annotations

from pathlib import Path

from sysone import DistillationConfig, SysOneDistillationTrainer, SysOneForDecision
from sysone.domain import examples_to_supervised_targets, load_domain_dataset, split_domain_dataset


def test_load_domain_template_jsonl_and_supervised_train(tiny_qwen3_student, tokenizer) -> None:
    template = Path(__file__).parent.parent / "examples" / "domain_template.jsonl"
    examples = load_domain_dataset(template)
    assert len(examples) == 12
    assert any(ex.mode == "choice" for ex in examples)
    assert any(ex.mode == "noul" for ex in examples)
    assert any(ex.mode == "score" for ex in examples)
    assert all(ex.label is not None for ex in examples)

    train_ex, val_ex, test_ex = split_domain_dataset(examples, val_ratio=0.15, test_ratio=0.15)
    assert len(train_ex) + len(val_ex) + len(test_ex) == len(examples)

    train_targets = examples_to_supervised_targets(train_ex)
    val_targets = examples_to_supervised_targets(val_ex)

    student = SysOneForDecision.from_model(tiny_qwen3_student, tokenizer=tokenizer, zero_shot_init=True)
    trainer = SysOneDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(strategy="head_only", epochs=6, lr=1e-2),
    )
    report = trainer.train(train_targets, val_targets=val_targets)
    assert report.final_loss < report.initial_loss


def test_load_domain_csv_with_pipe_options(tmp_path: Path) -> None:
    csv_file = tmp_path / "tickets.csv"
    csv_file.write_text(
        "state,options,mode,label\n"
        "Refund my double charge,billing|logistics|support,choice,billing\n"
        "Contains credit card 4111...,Has PII?,noul,yes\n",
        encoding="utf-8",
    )
    examples = load_domain_dataset(csv_file)
    assert len(examples) == 2
    assert examples[0].options == ["billing", "logistics", "support"]
    assert examples[0].label == 0
    assert examples[1].mode == "noul"
    assert examples[1].label == 1
