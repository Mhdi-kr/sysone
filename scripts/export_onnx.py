"""Export a trained `SysOneDecisionHead` (`head.safetensors`) to ONNX for WebGPU/WASM serving.

Usage:
  uv run python scripts/export_onnx.py \
    --head-dir reports_arc_v2_qwen4_to_qwen35_0.8b/exported_student_head \
    --output docs/sysone_head.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from sysone.surgery import load_jev_head


class _OnnxHeadWrapper(nn.Module):
    """ONNX-friendly wrapper returning raw logits and calibrated temperatures."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.head = head

    def forward(self, state_hidden: torch.Tensor, option_hidden: torch.Tensor) -> torch.Tensor:
        return self.head(state_hidden, option_hidden)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SysOneDecisionHead to ONNX.")
    parser.add_argument(
        "--head-dir",
        type=str,
        default="reports_arc_v2_qwen4_to_qwen35_0.8b/exported_student_head",
        help="Directory containing head.safetensors and decision_config.json.",
    )
    parser.add_argument("--output", type=str, default="docs/sysone_head.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    head, cfg = load_jev_head(args.head_dir, device="cpu")
    head.eval()
    wrapper = _OnnxHeadWrapper(head).eval()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_state = torch.randn(1, cfg.hidden_size, dtype=torch.float32)
    dummy_opts = torch.randn(4, cfg.hidden_size, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_state, dummy_opts),
        str(out_path),
        input_names=["state_hidden", "option_hidden"],
        output_names=["logits"],
        dynamic_axes={
            "option_hidden": {0: "num_options"},
            "logits": {0: "num_options"},
        },
        opset_version=args.opset,
        dynamo=False,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported SysOneDecisionHead ONNX to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
