"""SysOne v2 Multi-Task Surgical Distillation Pipeline (All 4 Accuracy Levers).

Combines:
  1. LoRA backbone adaptation + Jev/SysOne head fine-tuning (with val-KL early stopping).
  2. Multi-task Hugging Face dataset mix across all 3 primitives:
     - `choice`: `arc` (ARC-Challenge), `ag_news`, `mnli`
     - `noul`:   `boolq`
     - `score`:  `stsb` (0-5 ordered similarity rubric with Ordinal EMD loss)
  3. Comparative permutation-averaged Ollama `qwen4:latest` teacher scoring.
  4. Multi-layer feature fusion (`num_fusion_layers=4`, initialized to final layer).

Usage:
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
  uv run python scripts/train_v2_multitask.py \
    --ollama-url http://192.168.0.2:11434 \
    --ollama-model qwen4:latest \
    --student-model Qwen/Qwen3.5-0.8B \
    --train-per-task 60 --val-per-task 15 --test-per-task 25 \
    --epochs 4 --lr 2e-4 --lora-r 16 --num-fusion-layers 4 \
    --output-dir reports_v2_multitask
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Disable OS/macOS system HTTP proxy for Hugging Face Hub downloads
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

try:
    import httpx as _httpx
except ImportError:
    import httpx2 as _httpx
import torch
from huggingface_hub import set_client_factory
from transformers import AutoTokenizer

set_client_factory(lambda: _httpx.Client(trust_env=False, follow_redirects=True, timeout=120.0))

from sysone import (
    DistillationConfig,
    OllamaSysOneTeacher,
    StageReportWriter,
    SysOneDistillationTrainer,
    SysOneForDecision,
    SysOneHeadConfig,
    TemperatureCalibrator,
    evaluate_decision_model,
    load_teacher_targets_jsonl,
)
from sysone.datasets_hf import load_multitask_hf_dataset


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SysOne v2 multi-task LoRA + 4-layer fusion distillation.")
    parser.add_argument("--ollama-url", type=str, required=True)
    parser.add_argument("--ollama-model", type=str, default="qwen4:latest")
    parser.add_argument("--student-model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["arc", "ag_news", "mnli", "boolq", "stsb"],
        choices=["arc", "ag_news", "mnli", "boolq", "stsb"],
    )
    parser.add_argument("--train-per-task", type=int, default=60)
    parser.add_argument("--val-per-task", type=int, default=15)
    parser.add_argument("--test-per-task", type=int, default=25)
    parser.add_argument("--strategy", type=str, default="lora", choices=["head_only", "lora", "full"])
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--num-fusion-layers", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--prior-anchor", type=float, default=0.05)
    parser.add_argument("--label-weight", type=float, default=0.25)
    parser.add_argument("--max-teacher-entropy", type=float, default=1.2)
    parser.add_argument("--output-dir", type=str, default="reports_v2_multitask")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    writer = StageReportWriter(out_dir)
    device = _select_device()
    dtype = torch.bfloat16 if device.type in ("cpu", "cuda") else torch.float16

    print(
        f"[SysOne v2] Loading multi-task datasets {args.datasets} "
        f"(train={args.train_per_task}/task, val={args.val_per_task}/task, test={args.test_per_task}/task)...",
        flush=True,
    )
    train_ex, val_ex, test_by_task = load_multitask_hf_dataset(
        datasets=tuple(args.datasets),
        train_per_task=args.train_per_task,
        val_per_task=args.val_per_task,
        test_per_task=args.test_per_task,
    )

    # Stage 1-2: Comparative permutation-averaged Ollama Qwen4 teacher scoring (with JSONL caching)
    teacher = OllamaSysOneTeacher(
        base_url=args.ollama_url,
        model=args.ollama_model,
        comparative_mode=True,
        num_permutations=2,
    )
    train_jsonl = out_dir / "teacher_train_targets.jsonl"
    val_jsonl = out_dir / "teacher_val_targets.jsonl"

    if train_jsonl.exists() and len(load_teacher_targets_jsonl(train_jsonl)) == len(train_ex):
        print(f"[Stage 2] Reusing cached train targets from {train_jsonl}", flush=True)
        train_targets = load_teacher_targets_jsonl(train_jsonl)
    else:
        print(f"[Stage 2] Scoring {len(train_ex)} multi-task train examples via {args.ollama_model} (comparative)...", flush=True)
        train_targets, train_label_report = teacher.generate_targets(train_ex, output_jsonl=train_jsonl)
        writer.write_teacher_labeling_stage(
            "stage_02_teacher_labeling",
            f"Stage 2: Multi-Task Comparative Teacher Labeling ({args.ollama_model})",
            train_label_report.to_dict(),
        )

    if val_jsonl.exists() and len(load_teacher_targets_jsonl(val_jsonl)) == len(val_ex):
        val_targets = load_teacher_targets_jsonl(val_jsonl)
    else:
        print(f"[Stage 2] Scoring {len(val_ex)} multi-task val examples...", flush=True)
        val_targets, _ = teacher.generate_targets(val_ex, output_jsonl=val_jsonl)

    test_targets_by_task = {}
    for task_name, task_examples in test_by_task.items():
        t_jsonl = out_dir / f"teacher_test_{task_name}.jsonl"
        if t_jsonl.exists() and len(load_teacher_targets_jsonl(t_jsonl)) == len(task_examples):
            test_targets_by_task[task_name] = load_teacher_targets_jsonl(t_jsonl)
        else:
            print(f"[Stage 2] Scoring {len(task_examples)} test examples for {task_name}...", flush=True)
            t_targets, _ = teacher.generate_targets(task_examples, output_jsonl=t_jsonl)
            test_targets_by_task[task_name] = t_targets

    # Stage 3: Load & perform surgery on student with 4-layer feature fusion
    print(f"[Stage 3] Loading {args.student_model} on {device} (num_fusion_layers={args.num_fusion_layers})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    head_cfg = SysOneHeadConfig(
        hidden_size=1,
        head_dim=args.head_dim,
        num_fusion_layers=args.num_fusion_layers,
        dropout=args.dropout,
    )
    student = SysOneForDecision.from_pretrained_qwen(
        args.student_model,
        tokenizer=tokenizer,
        head_config=head_cfg,
        zero_shot_init=True,
        dtype=dtype,
    ).to(device)
    writer.write_surgery_stage(
        "stage_03_student_surgery",
        f"Stage 3: Student Surgery + {args.num_fusion_layers}-Layer Fusion ({args.student_model})",
        student.surgery_report.to_dict(),
    )

    # Baseline per-task evaluation (Before Distillation)
    eval_rows = []
    for task_name, task_examples in test_by_task.items():
        r_before = evaluate_decision_model(
            student,
            task_examples,
            tokenizer=tokenizer,
            model_label=f"{task_name} · Before",
            teacher_targets=test_targets_by_task[task_name],
            invariance_sample_size=2,
        )
        eval_rows.append(r_before.to_dict())

    # Stage 4: Multi-Task LoRA + 4-Layer Fusion Distillation
    print(f"[Stage 4] Distilling ({args.strategy}, lora_r={args.lora_r}, epochs={args.epochs}, lr={args.lr})...", flush=True)
    trainer = SysOneDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(
            strategy=args.strategy,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            prior_anchor_weight=args.prior_anchor,
            label_loss_weight=args.label_weight,
            max_teacher_entropy=args.max_teacher_entropy,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            shuffle_options=True,
        ),
    )
    distill_report = trainer.train(train_targets, val_targets=val_targets)
    writer.write_distillation_stage(
        "stage_04_multitask_distillation",
        f"Stage 4: Multi-Task {args.strategy.upper()} Distillation ({args.student_model})",
        distill_report.to_dict(),
    )

    # Stage 5: Per-Primitive Post-Hoc Temperature Calibration (`choice`, `score`, `noul`)
    print("[Stage 5] Calibrating per-primitive temperatures (choice, score, noul)...", flush=True)
    calibrator = TemperatureCalibrator(max_iter=40)
    for prim in ("choice", "score", "noul"):
        prim_val = [ex for ex in val_ex if ex.mode == prim]
        if prim_val:
            cal_rep = calibrator.calibrate_model(student, prim_val, tokenizer=tokenizer)
            writer.write_calibration_stage(
                f"stage_05_calibration_{prim}",
                f"Stage 5: Post-Hoc Temperature Calibration ({prim})",
                cal_rep.to_dict(),
            )

    # Export head.safetensors + decision_config.json + lora_adapter/
    saved = student.save_pretrained(out_dir / "exported_v2_student", head_only=True)
    print(f"Saved v2 artifacts: {saved}", flush=True)

    # Stage 6: Per-Task Evaluation (After Distillation + Calibration)
    for task_name, task_examples in test_by_task.items():
        r_after = evaluate_decision_model(
            student,
            task_examples,
            tokenizer=tokenizer,
            model_label=f"{task_name} · v2 Distilled",
            teacher_targets=test_targets_by_task[task_name],
            invariance_sample_size=2,
        )
        eval_rows.append(r_after.to_dict())

    writer.write_evaluation_stage(
        "stage_06_multitask_evaluation",
        "Stage 6: Multi-Task Evaluation Across All 5 Benchmarks (Before vs v2)",
        eval_rows,
    )
    master = writer.write_master_report()
    print(f"SysOne v2 pipeline complete! Master report: {master}", flush=True)


if __name__ == "__main__":
    main()
