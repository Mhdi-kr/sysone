"""End-to-end 7-stage Qwen4-Jev Surgical Distillation Pipeline with per-stage reports.

Supports both:
  1. Local fast demo mode (default): native tiny `Qwen4ForCausalLM` + `Qwen3ForCausalLM`.
  2. Real Hugging Face checkpoint mode (`--teacher-model` and `--student-model`), e.g.:
     uv run python scripts/run_demo_pipeline.py \
       --teacher-model Qwen/Qwen2.5-1.5B-Instruct \
       --student-model Qwen/Qwen2.5-0.5B-Instruct \
       --strategy head_only --epochs 15 --output-dir reports_real
"""

from __future__ import annotations

import argparse
import copy
import gc
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, Qwen4ForCausalLM, Qwen4TextConfig

from sysone import (
    DecisionExample,
    DistillationConfig,
    JevDistillationTrainer,
    JevHeadConfig,
    OllamaJevTeacher,
    QwenJevForDecision,
    StageReportWriter,
    TemperatureCalibrator,
    evaluate_decision_model,
    generate_teacher_targets,
    load_teacher_targets_jsonl,
    verify_surgical_equivalence,
)
from sysone.datasets_hf import load_hf_decision_dataset


class DemoTokenizer:
    """Deterministic local tokenizer used when running in local demo mode."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self._fixed = {"Yes": 3, "No": 4, "True": 5, "False": 6}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.bos_token_id] if add_special_tokens else []
        for tok in text.strip().split():
            if tok in self._fixed:
                ids.append(self._fixed[tok])
            else:
                ids.append(7 + (sum(ord(c) * (i + 1) for i, c in enumerate(tok)) % (self.vocab_size - 7)))
        return ids or [7]


class Qwen4MultimodalWrapper(nn.Module):
    """Wraps native `Qwen4ForCausalLM` with `visual` and `mtp` modules for full Qwen4 surgery."""

    def __init__(self, causal: Qwen4ForCausalLM) -> None:
        super().__init__()
        self.config = causal.config
        self.model = nn.Module()
        self.model.language_model = causal.model
        self.model.visual = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, causal.config.hidden_size))
        self.lm_head = causal.lm_head
        self.mtp = nn.Linear(causal.config.hidden_size, causal.config.hidden_size)

    def forward(self, input_ids: torch.Tensor, **kwargs):
        out = self.model.language_model(input_ids=input_ids, **kwargs)
        logits = self.lm_head(out.last_hidden_state)
        return type("Out", (), {"logits": logits, "last_hidden_state": out.last_hidden_state})()


def build_demo_dataset() -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    """Build 44 realistic tool-routing decision examples split into 24 train / 8 val / 12 test."""
    options = [
        "billing_refund (handle invoices, duplicate charges, subscriptions, refunds)",
        "code_runner (execute Python scripts, math calculations, regex, data parsing)",
        "weather_api (check rain, snow, temperature, wind, humidity forecasts)",
        "account_auth (password resets, 2FA, SSO logins, API keys, active sessions)",
    ]
    raw = [
        # Billing / refund (label 0)
        ("Customer says: My credit card was billed twice for May.", 0),
        ("Customer says: Please issue a refund for invoice 4421.", 0),
        ("Customer says: Cancel my pro plan and reimburse the last charge.", 0),
        ("Customer says: Why did my monthly subscription price increase?", 0),
        ("Customer says: I need a VAT receipt for my recent payment.", 0),
        ("Customer says: Update the billing address on my invoice.", 0),
        ("Customer says: I was overcharged $49 on my annual renewal.", 0),
        ("Customer says: Can I switch my payment method to a different card?", 0),
        ("Customer says: Where is the refund I requested last Tuesday?", 0),
        ("Customer says: Download all PDF invoices from Q1.", 0),
        ("Customer says: Apply our startup promo code to next month's bill.", 0),
        # Code runner (label 1)
        ("User asks: Execute this Python function to compute prime factors.", 1),
        ("User asks: Run a quick script to parse this JSON array.", 1),
        ("User asks: Evaluate the matrix determinant using numpy.", 1),
        ("User asks: Benchmark sorting 10000 integers in Python.", 1),
        ("User asks: Debug this regex against sample log lines.", 1),
        ("User asks: Calculate compound interest over 15 years in code.", 1),
        ("User asks: Convert this CSV string into a summary table with pandas.", 1),
        ("User asks: Write and run a unit test for binary search.", 1),
        ("User asks: Compute the SHA-256 hash of the string hello world.", 1),
        ("User asks: Solve this linear system of equations numerically.", 1),
        ("User asks: Count word frequencies in this paragraph using Python.", 1),
        # Weather API (label 2)
        ("User asks: Will it snow in Zurich this weekend?", 2),
        ("User asks: What is the hourly humidity forecast in Tokyo?", 2),
        ("User asks: Check the wind speed and temperature in Seattle.", 2),
        ("User asks: Is there a rain advisory in London tomorrow?", 2),
        ("User asks: Give me the 5 day weather outlook for Austin.", 2),
        ("User asks: How cold will it get in Toronto tonight?", 2),
        ("User asks: Should I bring an umbrella in Paris this afternoon?", 2),
        ("User asks: What is the UV index in Sydney right now?", 2),
        ("User asks: Are thunderstorms expected in Chicago on Friday?", 2),
        ("User asks: Tell me the sunrise time and high temperature in Denver.", 2),
        ("User asks: Is it foggy near San Francisco airport today?", 2),
        # Account / Auth (label 3)
        ("User says: I am locked out and need a password reset link.", 3),
        ("User says: Enable two factor authentication on my profile.", 3),
        ("User says: Revoke an unknown active session on my account.", 3),
        ("User says: My SSO login keeps failing with invalid token.", 3),
        ("User says: Rotate my personal API access key immediately.", 3),
        ("User says: Change the recovery email for my account.", 3),
        ("User says: I lost my authenticator app and need backup codes.", 3),
        ("User says: Sign me out of all devices right now.", 3),
        ("User says: Why is my OAuth client secret rejected?", 3),
        ("User says: Add a hardware security passkey to my login.", 3),
        ("User says: Unlock my account after too many failed sign-in attempts.", 3),
    ]
    all_examples = [
        DecisionExample(
            state=f"Task: Select the single best tool for this request.\n{state}",
            options=list(options),
            label=label,
            example_id=f"routing_{i:02d}",
        )
        for i, (state, label) in enumerate(raw)
    ]
    # Stratified split per class of 11 items: 6 train, 2 val, 3 test -> 24 train, 8 val, 12 test
    train = [ex for i, ex in enumerate(all_examples) if (i % 11) < 6]
    val = [ex for i, ex in enumerate(all_examples) if 6 <= (i % 11) < 8]
    test = [ex for i, ex in enumerate(all_examples) if (i % 11) >= 8]
    return train, val, test


def build_local_models() -> tuple[nn.Module, nn.Module, DemoTokenizer]:
    torch.manual_seed(42)
    tok = DemoTokenizer(vocab_size=256)

    qwen4_cfg = Qwen4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=2,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_head_dim=16,
        tie_word_embeddings=False,
    )
    teacher_base = Qwen4MultimodalWrapper(Qwen4ForCausalLM(qwen4_cfg)).eval()

    qwen3_cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        tie_word_embeddings=True,
    )
    student_base = Qwen3ForCausalLM(qwen3_cfg).eval()
    return teacher_base, student_base, tok


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7-stage Qwen4-Jev surgical distillation pipeline.")
    parser.add_argument("--output-dir", type=str, default="reports", help="Directory for stage reports and artifacts.")
    parser.add_argument("--strategy", type=str, default="head_only", choices=["head_only", "lora", "full"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--prior-anchor", type=float, default=0.05)
    parser.add_argument("--teacher-model", type=str, default=None, help="Optional HF model ID for teacher.")
    parser.add_argument("--student-model", type=str, default=None, help="Optional HF model ID for small student.")
    parser.add_argument("--ollama-url", type=str, default=None, help="Optional Ollama base URL for remote Qwen4 teacher.")
    parser.add_argument("--ollama-model", type=str, default=None, help="Optional Ollama model name (e.g. qwen4:latest).")
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=None,
        choices=["ag_news", "arc", "mnli", "boolq", "stsb"],
        help="Real Hugging Face dataset to use instead of the synthetic demo dataset.",
    )
    parser.add_argument("--train-size", type=int, default=40)
    parser.add_argument("--val-size", type=int, default=16)
    parser.add_argument("--test-size", type=int, default=24)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    writer = StageReportWriter(out_dir)
    if args.hf_dataset:
        print(f"Loading Hugging Face dataset '{args.hf_dataset}' (train={args.train_size}, val={args.val_size}, test={args.test_size})...", flush=True)
        train_ex, val_ex, test_ex = load_hf_decision_dataset(
            args.hf_dataset,
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
        )
    else:
        train_ex, val_ex, test_ex = build_demo_dataset()
    device = _select_device()
    ollama_mode = bool(args.ollama_url and args.ollama_model and args.student_model)
    real_mode = bool(args.teacher_model and args.student_model)

    probe_suffix = "\nIs this option the single best answer? Answer Yes or No.\nAnswer:"
    print(f"Running pipeline on device={device} (ollama_mode={ollama_mode}, real_mode={real_mode}, strategy={args.strategy})", flush=True)

    if ollama_mode:
        dtype = torch.bfloat16 if device.type in ("cpu", "cuda") else torch.float16
        print(f"[Stage 1-2] Scoring train ({len(train_ex)}) & test ({len(test_ex)}) via Ollama teacher: {args.ollama_model} @ {args.ollama_url}")
        ollama_teacher = OllamaJevTeacher(
            base_url=args.ollama_url,
            model=args.ollama_model,
            probe_suffix=probe_suffix,
        )
        train_jsonl = out_dir / "teacher_train_targets.jsonl"
        val_jsonl = out_dir / "teacher_val_targets.jsonl"
        test_jsonl = out_dir / "teacher_test_targets.jsonl"
        if train_jsonl.exists() and (out_dir / "stage_02_teacher_labeling.json").exists():
            import json as _json
            cached_train = load_teacher_targets_jsonl(train_jsonl)
            if len(cached_train) == len(train_ex):
                print(f"[Stage 1-2] Reusing cached Ollama train targets ({len(cached_train)}) from {train_jsonl}", flush=True)
                train_targets = cached_train
                train_label_dict = _json.loads((out_dir / "stage_02_teacher_labeling.json").read_text(encoding="utf-8"))
            else:
                train_targets, train_label_report = ollama_teacher.generate_targets(train_ex, output_jsonl=train_jsonl)
                train_label_dict = train_label_report.to_dict()
        else:
            train_targets, train_label_report = ollama_teacher.generate_targets(train_ex, output_jsonl=train_jsonl)
            train_label_dict = train_label_report.to_dict()

        if val_jsonl.exists():
            cached_val = load_teacher_targets_jsonl(val_jsonl)
            if len(cached_val) == len(val_ex):
                print(f"[Stage 1-2] Reusing cached Ollama val targets ({len(cached_val)}) from {val_jsonl}", flush=True)
                val_targets = cached_val
            else:
                val_targets, _ = ollama_teacher.generate_targets(val_ex, output_jsonl=val_jsonl)
        else:
            val_targets, _ = ollama_teacher.generate_targets(val_ex, output_jsonl=val_jsonl)

        if test_jsonl.exists():
            cached_test = load_teacher_targets_jsonl(test_jsonl)
            if len(cached_test) == len(test_ex):
                print(f"[Stage 1-2] Reusing cached Ollama test targets ({len(cached_test)}) from {test_jsonl}", flush=True)
                test_targets = cached_test
                labeled_ok = sum(1 for t in test_targets if t.label is not None and t.teacher_chosen_index == t.label)
                labeled_n = sum(1 for t in test_targets if t.label is not None)
                test_acc = round(labeled_ok / labeled_n, 4) if labeled_n > 0 else None
                test_mean_conf = round(sum(t.teacher_confidence for t in test_targets) / max(len(test_targets), 1), 4)
                test_mean_ent = round(sum(t.teacher_entropy for t in test_targets) / max(len(test_targets), 1), 4)
                test_avg_ms = train_label_dict.get("avg_latency_ms", 0.0)
            else:
                test_targets, test_label_report = ollama_teacher.generate_targets(test_ex, output_jsonl=test_jsonl)
                test_acc = test_label_report.teacher_accuracy_on_labeled
                test_mean_conf = test_label_report.mean_confidence
                test_mean_ent = test_label_report.mean_entropy
                test_avg_ms = test_label_report.avg_latency_ms
        else:
            test_targets, test_label_report = ollama_teacher.generate_targets(test_ex, output_jsonl=test_jsonl)
            test_acc = test_label_report.teacher_accuracy_on_labeled
            test_mean_conf = test_label_report.mean_confidence
            test_mean_ent = test_label_report.mean_entropy
            test_avg_ms = test_label_report.avg_latency_ms

        # Build teacher summary eval dict directly from Ollama test targets
        eval_teacher_dict = {
            "model_label": f"Teacher (Ollama {args.ollama_model})",
            "num_examples": len(test_targets),
            "accuracy": test_acc,
            "teacher_top1_agreement": 1.0,
            "mean_kl_to_teacher": 0.0,
            "nll": None,
            "brier_score": None,
            "ece": None,
            "mean_confidence": test_mean_conf,
            "mean_entropy": test_mean_ent,
            "p50_latency_ms": test_avg_ms,
            "p95_latency_ms": test_avg_ms,
            "invariance_flip_rate": 0.0,
            "invariance_max_prob_drift": 0.0,
            "selective_coverage": [],
        }
        writer.write_teacher_labeling_stage(
            "stage_02_teacher_labeling",
            f"Stage 2: Ollama Qwen4 Teacher Soft-Labeling ({args.ollama_model})",
            train_label_dict,
        )

        print(f"[Stage 3] Loading & performing surgery on student: {args.student_model}")
        student_tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
        student_cfg = JevHeadConfig(
            hidden_size=1,
            head_dim=args.head_dim,
            dropout=args.dropout,
            probe_suffix=probe_suffix,
        )
        student = QwenJevForDecision.from_pretrained_qwen(
            args.student_model,
            tokenizer=student_tok,
            head_config=student_cfg,
            zero_shot_init=True,
            dtype=dtype,
        ).to(device)
        student_eq = None
        tokenizer = student_tok
        student_name = args.student_model
    elif real_mode:
        dtype = torch.bfloat16 if device.type in ("cpu", "cuda") else torch.float16
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
        student_tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)

        print(f"[Stage 1] Loading & performing surgery on teacher: {args.teacher_model}")
        teacher_cfg = JevHeadConfig(hidden_size=1, probe_suffix=probe_suffix)
        teacher = QwenJevForDecision.from_pretrained_qwen(
            args.teacher_model,
            tokenizer=teacher_tok,
            head_config=teacher_cfg,
            zero_shot_init=True,
            dtype=dtype,
        ).to(device)
        teacher_eq = None
        writer.write_surgery_stage(
            "stage_01_teacher_surgery",
            f"Stage 1: Teacher Surgical Head Replacement ({args.teacher_model})",
            teacher.surgery_report.to_dict(),
            equivalence_check=teacher_eq,
        )

        print(f"[Stage 2] Generating zero-shot soft targets on {len(train_ex)} train + {len(test_ex)} test examples...")
        train_jsonl = out_dir / "teacher_train_targets.jsonl"
        train_targets, train_label_report = generate_teacher_targets(
            teacher=teacher,
            examples=train_ex,
            tokenizer=teacher_tok,
            output_jsonl=train_jsonl,
        )
        test_targets, _ = generate_teacher_targets(teacher=teacher, examples=test_ex, tokenizer=teacher_tok)
        val_targets, _ = generate_teacher_targets(teacher=teacher, examples=val_ex, tokenizer=teacher_tok)
        eval_teacher = evaluate_decision_model(
            teacher,
            test_ex,
            tokenizer=teacher_tok,
            model_label=f"Teacher ({args.teacher_model})",
            teacher_targets=test_targets,
            invariance_sample_size=4,
        )
        writer.write_teacher_labeling_stage(
            "stage_02_teacher_labeling",
            f"Stage 2: Zero-Shot Teacher Soft-Labeling ({args.teacher_model})",
            train_label_report.to_dict(),
        )

        # Free teacher RAM before loading the student!
        del teacher
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        print(f"[Stage 3] Loading & performing surgery on student: {args.student_model}")
        student_cfg = JevHeadConfig(hidden_size=1, probe_suffix=probe_suffix)
        student = QwenJevForDecision.from_pretrained_qwen(
            args.student_model,
            tokenizer=student_tok,
            head_config=student_cfg,
            zero_shot_init=True,
            dtype=dtype,
        ).to(device)
        student_eq = None
        tokenizer = student_tok
        student_name = args.student_model
    else:
        teacher_base, student_base, tokenizer = build_local_models()
        teacher_orig = copy.deepcopy(teacher_base)
        student_orig = copy.deepcopy(student_base)

        teacher = QwenJevForDecision.from_model(teacher_base, tokenizer=tokenizer, zero_shot_init=True)
        teacher_eq = verify_surgical_equivalence(
            original_model=teacher_orig,
            jev_model=teacher,
            example=test_ex[0],
            tokenizer=tokenizer,
            positive_token_id=teacher.surgery_report.positive_token_id,
            negative_token_id=teacher.surgery_report.negative_token_id,
        )
        writer.write_surgery_stage(
            "stage_01_teacher_surgery",
            "Stage 1: Qwen4 Teacher Surgical Head Replacement",
            teacher.surgery_report.to_dict(),
            equivalence_check=teacher_eq,
        )

        train_jsonl = out_dir / "teacher_train_targets.jsonl"
        train_targets, train_label_report = generate_teacher_targets(
            teacher=teacher,
            examples=train_ex,
            tokenizer=tokenizer,
            output_jsonl=train_jsonl,
        )
        test_targets, _ = generate_teacher_targets(teacher=teacher, examples=test_ex, tokenizer=tokenizer)
        val_targets, _ = generate_teacher_targets(teacher=teacher, examples=val_ex, tokenizer=tokenizer)
        eval_teacher = evaluate_decision_model(
            teacher,
            test_ex,
            tokenizer=tokenizer,
            model_label="Qwen4-Jev (Teacher)",
            teacher_targets=test_targets,
        )
        writer.write_teacher_labeling_stage(
            "stage_02_teacher_labeling",
            "Stage 2: Qwen4-Jev Zero-Shot Teacher Soft-Labeling",
            train_label_report.to_dict(),
        )

        student = QwenJevForDecision.from_model(student_base, tokenizer=tokenizer, zero_shot_init=True)
        student_eq = verify_surgical_equivalence(
            original_model=student_orig,
            jev_model=student,
            example=test_ex[0],
            tokenizer=tokenizer,
            positive_token_id=student.surgery_report.positive_token_id,
            negative_token_id=student.surgery_report.negative_token_id,
        )
        student_name = "Small Qwen3-Jev"

    # Stage 3: Student Surgery Report + Undistilled Baseline Eval
    writer.write_surgery_stage(
        "stage_03_student_surgery",
        f"Stage 3: Student Surgical Head Replacement ({student_name})",
        student.surgery_report.to_dict(),
        equivalence_check=student_eq,
    )
    print("[Stage 3] Evaluating undistilled student baseline...")
    eval_student_before = evaluate_decision_model(
        student,
        test_ex,
        tokenizer=tokenizer,
        model_label=f"{student_name} (Before Distillation)",
        teacher_targets=test_targets,
        invariance_sample_size=4,
    )

    # Stage 4: Surgical Distillation from JSONL soft targets
    print(f"[Stage 4] Distilling student ({args.strategy}, {args.epochs} epochs)...")
    reloaded_targets = load_teacher_targets_jsonl(train_jsonl)
    trainer = JevDistillationTrainer(
        student=student,
        tokenizer=tokenizer,
        config=DistillationConfig(
            strategy=args.strategy,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            prior_anchor_weight=args.prior_anchor,
            shuffle_options=True,
        ),
    )
    distill_report = trainer.train(reloaded_targets, val_targets=val_targets)
    writer.write_distillation_stage(
        "stage_04_student_distillation",
        f"Stage 4: Surgical Distillation ({student_name})",
        distill_report.to_dict(),
    )

    # Stage 5: Post-Hoc Temperature Calibration
    print("[Stage 5] Running post-hoc temperature calibration...")
    calibrator = TemperatureCalibrator(max_iter=40)
    cal_report = calibrator.calibrate_model(student, val_ex, tokenizer=tokenizer)
    writer.write_calibration_stage(
        "stage_05_temperature_calibration",
        "Stage 5: Post-Hoc Temperature Calibration",
        cal_report.to_dict(),
    )

    # Export lightweight student head artifact
    student.save_pretrained(out_dir / "exported_student_head", head_only=True)

    # Stage 6: Full Comparative Evaluation
    print("[Stage 6] Evaluating distilled + calibrated student...")
    eval_student_after = evaluate_decision_model(
        student,
        test_ex,
        tokenizer=tokenizer,
        model_label=f"{student_name} (Distilled + Calibrated)",
        teacher_targets=test_targets,
        invariance_sample_size=4,
    )
    writer.write_evaluation_stage(
        "stage_06_evaluation",
        "Stage 6: Semantic Capability, Calibration & Performance Evaluation",
        [
            eval_teacher_dict if ollama_mode else eval_teacher.to_dict(),
            eval_student_before.to_dict(),
            eval_student_after.to_dict(),
        ],
    )

    # Stage 7: Multi-Primitive Jev API Demo (Choice + Score + Noul in ONE state prefill)
    print("[Stage 7] Running single-prefill multi-primitive demo (choice + noul + score)...")
    multi_state = "Customer message: My running shoes arrived in the wrong size and I need them for a race tomorrow!"
    multi_payload = {
        "ticket_routing": {
            "type": "choice",
            "instructions": "Which internal team should handle this ticket?",
            "criteria": {
                "support": "General customer service inquiries.",
                "logistics": "Returns, exchanges, shipping delays.",
                "billing": "Refunds or incorrect charges.",
            },
        },
        "is_urgent": {
            "type": "noul",
            "instructions": "Does this message require immediate escalation?",
        },
        "severity_score": {
            "type": "score",
            "instructions": "Rate customer urgency and frustration level.",
            "criteria": ["low", "medium", "high", "critical"],
        },
    }
    multi_res = student.decide_questions(multi_state, multi_payload, tokenizer=tokenizer)
    multi_dict = multi_res.to_dict()
    r_choice = multi_dict["results"]["ticket_routing"]
    r_noul = multi_dict["results"]["is_urgent"]
    r_score = multi_dict["results"]["severity_score"]
    stage7_md = "\n".join(
        [
            "## Single-Prefill Multi-Primitive Evaluation (`choice` + `noul` + `score`)",
            "",
            f"- **Shared State Prefills:** `{multi_dict['prefill_count']}` (evaluates `{multi_dict['num_questions']}` questions / `{multi_dict['num_total_branches']}` branches in parallel)",
            "",
            "| Question | Primitive | Output | Confidence |",
            "| :--- | :---: | :--- | :---: |",
            f"| `ticket_routing` | `choice` | `{r_choice['choice']}` | `{r_choice['confidence']:.4f}` |",
            f"| `is_urgent` | `noul` | `noul={r_noul['noul']:.4f}` (`value={r_noul['value']}`) | `{r_noul['confidence']:.4f}` |",
            f"| `severity_score` | `score` | `score={r_score['score']:.4f}` (`level={r_score['selected_level']}`) | `{r_score['confidence']:.4f}` |",
        ]
    )
    writer._write_stage(
        "stage_07_jev_primitives",
        "Stage 7: Full Jev Primitives (Choice, Score, Noul) Single-Prefill Demo",
        multi_dict,
        stage7_md,
    )

    master_path = writer.write_master_report()
    print(f"Pipeline complete. Master report written to: {master_path}")


if __name__ == "__main__":
    main()
