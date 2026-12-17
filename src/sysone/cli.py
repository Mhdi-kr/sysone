"""User-friendly CLIs for domain adoption (`sysone-adapt`) and serving (`sysone-serve`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import uvicorn
from transformers import AutoTokenizer

from sysone.calibrate import TemperatureCalibrator
from sysone.config import JevHeadConfig
from sysone.distill import DistillationConfig, JevDistillationTrainer
from sysone.domain import examples_to_supervised_targets, load_domain_dataset, split_domain_dataset
from sysone.eval import evaluate_decision_model
from sysone.modeling import QwenJevForDecision
from sysone.ollama_teacher import OllamaJevTeacher
from sysone.reporting import StageReportWriter
from sysone.server import create_app


def _disable_system_proxy() -> None:
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(k, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    try:
        from huggingface_hub import set_client_factory
        try:
            import httpx as _httpx
        except ImportError:
            import httpx2 as _httpx
        set_client_factory(lambda: _httpx.Client(trust_env=False, follow_redirects=True, timeout=120.0))
    except Exception:
        pass


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def adapt_main() -> None:
    """CLI entrypoint (`sysone-adapt`): train a domain-specific SysOne model in one command."""
    parser = argparse.ArgumentParser(
        prog="sysone-adapt",
        description="Adapt SysOne to your own domain JSONL/CSV (with or without an Ollama teacher).",
    )
    parser.add_argument("--data", type=str, required=True, help="Path to your domain .jsonl, .json, or .csv file.")
    parser.add_argument("--student-model", type=str, default="Qwen/Qwen3.5-0.8B", help="Base student HF model.")
    parser.add_argument("--ollama-url", type=str, default=None, help="Optional Ollama URL for unlabeled distillation.")
    parser.add_argument("--ollama-model", type=str, default="qwen4:latest", help="Ollama teacher model name.")
    parser.add_argument("--strategy", type=str, default="lora", choices=["head_only", "lora", "full"])
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--num-fusion-layers", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--output-dir", type=str, default="domain_out")
    parser.add_argument("--no-proxy", action="store_true", help="Bypass OS/macOS HTTP proxy for HF downloads.")
    args = parser.parse_args()

    if args.no_proxy:
        _disable_system_proxy()

    out_dir = Path(args.output_dir)
    writer = StageReportWriter(out_dir)
    device = _select_device()
    dtype = torch.bfloat16 if device.type in ("cpu", "cuda") else torch.float16

    examples = load_domain_dataset(args.data)
    train_ex, val_ex, test_ex = split_domain_dataset(examples, val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    print(f"[sysone-adapt] Loaded {len(examples)} examples -> train={len(train_ex)}, val={len(val_ex)}, test={len(test_ex)}", flush=True)

    # Generate targets via Ollama teacher (for unlabeled/distilled data) or directly from labels
    if args.ollama_url:
        teacher = OllamaJevTeacher(base_url=args.ollama_url, model=args.ollama_model, comparative_mode=True)
        train_targets, label_rep = teacher.generate_targets(train_ex, output_jsonl=out_dir / "teacher_train.jsonl")
        val_targets, _ = teacher.generate_targets(val_ex, output_jsonl=out_dir / "teacher_val.jsonl")
        test_targets, _ = teacher.generate_targets(test_ex, output_jsonl=out_dir / "teacher_test.jsonl")
        writer.write_teacher_labeling_stage("stage_01_teacher", f"Teacher Labeling ({args.ollama_model})", label_rep.to_dict())
        label_weight = 0.25 if any(ex.label is not None for ex in train_ex) else 0.0
    else:
        train_targets = examples_to_supervised_targets(train_ex)
        val_targets = examples_to_supervised_targets(val_ex)
        test_targets = examples_to_supervised_targets(test_ex)
        label_weight = 0.0

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    cfg = JevHeadConfig(hidden_size=1, head_dim=args.head_dim, num_fusion_layers=args.num_fusion_layers, dropout=0.2)
    student = QwenJevForDecision.from_pretrained_qwen(
        args.student_model, tokenizer=tokenizer, head_config=cfg, zero_shot_init=True, dtype=dtype
    ).to(device)
    writer.write_surgery_stage("stage_02_surgery", f"Student Surgery ({args.student_model})", student.surgery_report.to_dict())

    eval_before = evaluate_decision_model(
        student, test_ex, tokenizer=tokenizer, model_label="Before Adaptation", teacher_targets=test_targets, invariance_sample_size=4
    )

    trainer = JevDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(
            strategy=args.strategy,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            label_loss_weight=label_weight,
        ),
    )
    distill_rep = trainer.train(train_targets, val_targets=val_targets)
    writer.write_distillation_stage("stage_03_training", f"Domain Adaptation ({args.strategy})", distill_rep.to_dict())

    calibrator = TemperatureCalibrator(max_iter=40)
    for prim in ("choice", "score", "noul"):
        prim_val = [ex for ex in val_ex if ex.mode == prim and ex.label is not None]
        if prim_val:
            cal_rep = calibrator.calibrate_model(student, prim_val, tokenizer=tokenizer)
            writer.write_calibration_stage(f"stage_04_calibration_{prim}", f"Calibration ({prim})", cal_rep.to_dict())

    model_dir = out_dir / "model"
    student.save_pretrained(model_dir, head_only=True)

    eval_after = evaluate_decision_model(
        student, test_ex, tokenizer=tokenizer, model_label="After Adaptation", teacher_targets=test_targets, invariance_sample_size=4
    )
    writer.write_evaluation_stage("stage_05_eval", "Domain Evaluation (Before vs After)", [eval_before.to_dict(), eval_after.to_dict()])
    master = writer.write_master_report()

    print(f"\nDone! Model saved to: {model_dir}")
    print(f"Report written to:    {master}")
    print(f"Serve it now with:    uv run sysone-serve --model {args.student_model} --head-dir {model_dir}")


def serve_main() -> None:
    """CLI entrypoint (`sysone-serve`): launch the FastAPI `/v1/decide` server + Playground UI."""
    parser = argparse.ArgumentParser(prog="sysone-serve", description="Serve SysOne API + Playground UI.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--head-dir", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-proxy", action="store_true")
    args = parser.parse_args()

    if args.no_proxy:
        _disable_system_proxy()

    device = _select_device()
    dtype = torch.bfloat16 if device.type in ("cpu", "cuda") else torch.float16
    head_path = Path(args.head_dir) if args.head_dir else None
    has_head = bool(head_path and (head_path / "head.safetensors").exists())

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = QwenJevForDecision.from_pretrained_qwen(
        args.model,
        tokenizer=tokenizer,
        head_dir=head_path if has_head else None,
        zero_shot_init=not has_head,
        dtype=dtype,
    ).to(device)
    model.eval()

    app = create_app(model=model, tokenizer=tokenizer, model_name=args.model, head_loaded=has_head)
    print(f"SysOne Playground ready at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
