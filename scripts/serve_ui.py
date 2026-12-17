"""Launch the Qwen4-Jev FastAPI server and interactive Playground UI.

Examples:
  # Serve your distilled Qwen/Qwen3.5-0.8B + exported Jev head (default):
  uv run python scripts/serve_ui.py

  # Serve with a custom base model and head directory:
  uv run python scripts/serve_ui.py \
    --model Qwen/Qwen3.5-0.8B \
    --head-dir reports_arc_v2_qwen4_to_qwen35_0.8b/exported_student_head \
    --port 8765
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import uvicorn
from transformers import AutoTokenizer

from sysone import JevHeadConfig, QwenJevForDecision
from sysone.server import create_app


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Qwen4-Jev API + Playground UI.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B", help="Base HF Qwen model ID.")
    parser.add_argument(
        "--head-dir",
        type=str,
        default="reports_arc_v2_qwen4_to_qwen35_0.8b/exported_student_head",
        help="Optional directory with head.safetensors + decision_config.json.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    device = _select_device()
    dtype = torch.bfloat16 if device.type in ("cpu", "cuda") else torch.float16

    head_path = Path(args.head_dir) if args.head_dir else None
    has_head = bool(head_path and (head_path / "head.safetensors").exists())

    print(f"Loading {args.model} on {device} (head_dir={head_path if has_head else 'zero-shot'})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = JevHeadConfig(
        hidden_size=1,
        probe_suffix="\nIs this option the single best answer? Answer Yes or No.\nAnswer:",
    )
    model = QwenJevForDecision.from_pretrained_qwen(
        args.model,
        tokenizer=tokenizer,
        head_config=cfg,
        head_dir=head_path if has_head else None,
        zero_shot_init=not has_head,
        dtype=dtype,
    ).to(device)
    model.eval()

    app = create_app(
        model=model,
        tokenizer=tokenizer,
        model_name=args.model,
        head_loaded=has_head,
    )
    print(f"Qwen4-Jev Playground ready at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
