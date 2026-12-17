"""Stage-by-stage Markdown and JSON report generator for the Qwen4-Jev pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class StageReportWriter:
    """Writes a Markdown + JSON report at every stage and compiles a master pipeline summary."""

    output_dir: Path
    stages: list[dict[str, Any]] = field(default_factory=list)

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stages = []

    def _write_stage(
        self,
        stage_id: str,
        title: str,
        data: dict[str, Any],
        markdown_body: str,
    ) -> tuple[Path, Path]:
        md_path = self.output_dir / f"{stage_id}.md"
        json_path = self.output_dir / f"{stage_id}.json"

        header = (
            f"# {title}\n\n"
            f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}_\n\n"
        )
        md_path.write_text(header + markdown_body.strip() + "\n", encoding="utf-8")
        json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

        self.stages.append(
            {
                "stage_id": stage_id,
                "title": title,
                "markdown_path": str(md_path),
                "json_path": str(json_path),
                "data": data,
            }
        )
        return md_path, json_path

    def write_surgery_stage(
        self,
        stage_id: str,
        title: str,
        surgery_data: dict[str, Any],
        equivalence_check: dict[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        payload = {"surgery": surgery_data}
        if equivalence_check is not None:
            payload["surgical_equivalence"] = equivalence_check

        stripped = ", ".join(f"`{m}`" for m in surgery_data["stripped_modules"]) or "_none_"
        lines = [
            "## Surgery Summary",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Original Model Class | `{surgery_data['model_class']}` |",
            f"| Extracted Text Backbone | `{surgery_data['backbone_class']}` |",
            f"| Parameters Before | `{surgery_data['params_before']:,}` |",
            f"| Backbone Parameters After | `{surgery_data['params_after_backbone']:,}` |",
            f"| Jev Head Parameters | `{surgery_data['params_jev_head']:,}` |",
            f"| Total Parameters After | `{surgery_data['params_after_total']:,}` |",
            f"| Parameters Removed | `{surgery_data['params_removed']:,}` ({surgery_data['reduction_pct']}%) |",
            f"| Stripped Modules | {stripped} |",
            f"| `embed_tokens` Preserved | `{surgery_data['embed_tokens_preserved']}` |",
            f"| Zero-Shot Probe Init | `{surgery_data['zero_shot_initialized']}` "
            f"(`{surgery_data.get('positive_token')}` vs `{surgery_data.get('negative_token')}`) |",
        ]

        if equivalence_check is not None:
            status = "PASS" if equivalence_check["passed"] else "FAIL"
            lines.extend(
                [
                    "",
                    "## Zero-Shot Surgical Equivalence Gate",
                    "",
                    f"- **Status:** `{status}`",
                    f"- **Max Absolute Logit Diff (`lm_head[Yes]-lm_head[No]` vs `JevDecisionHead`):** `{equivalence_check['max_abs_diff']:.2e}`",
                    f"- **Original Logits:** `{equivalence_check['original_lm_head_logits']}`",
                    f"- **Jev Head Logits:** `{equivalence_check['jev_head_logits']}`",
                ]
            )

        return self._write_stage(stage_id, title, payload, "\n".join(lines))

    def write_teacher_labeling_stage(
        self,
        stage_id: str,
        title: str,
        labeling_data: dict[str, Any],
    ) -> tuple[Path, Path]:
        acc = (
            f"{labeling_data['teacher_accuracy_on_labeled'] * 100:.2f}%"
            if labeling_data.get("teacher_accuracy_on_labeled") is not None
            else "N/A (unlabeled)"
        )
        lines = [
            "## Teacher Zero-Shot Soft-Label Generation",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Examples Scored | `{labeling_data['num_examples']}` |",
            f"| Total Wall Time | `{labeling_data['total_time_sec']} s` |",
            f"| Avg Single-Pass Latency | `{labeling_data['avg_latency_ms']} ms` |",
            f"| Throughput | `{labeling_data['throughput_examples_per_sec']} ex/s` |",
            f"| Mean Teacher Confidence | `{labeling_data['mean_confidence']}` |",
            f"| Mean Predictive Entropy | `{labeling_data['mean_entropy']}` |",
            f"| Teacher Accuracy (if labeled) | `{acc}` |",
            f"| Output JSONL | `{labeling_data.get('output_jsonl')}` |",
        ]
        return self._write_stage(stage_id, title, labeling_data, "\n".join(lines))

    def write_distillation_stage(
        self,
        stage_id: str,
        title: str,
        distill_data: dict[str, Any],
    ) -> tuple[Path, Path]:
        lines = [
            "## Student Surgical Distillation Summary",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Strategy | `{distill_data['strategy']}` |",
            f"| Trainable Parameters | `{distill_data['trainable_params']:,}` / `{distill_data['total_params']:,}` ({distill_data['trainable_pct']}%) |",
            f"| Epochs (Best Val Epoch) | `{distill_data['epochs']}` (best: `{distill_data.get('best_epoch', distill_data['epochs'])}`) |",
            f"| Loss (Initial -> Final) | `{distill_data['initial_loss']}` -> `{distill_data['final_loss']}` |",
            f"| KL Divergence (Initial -> Final) | `{distill_data['initial_kl']}` -> `{distill_data['final_kl']}` |",
            f"| Teacher Top-1 Agreement (Initial -> Final) | `{distill_data['initial_teacher_agreement'] * 100:.1f}%` -> `{distill_data['final_teacher_agreement'] * 100:.1f}%` |",
            f"| Total Training Time | `{distill_data['total_time_sec']} s` |",
            "",
            "## Per-Epoch Trajectory",
            "",
            "| Epoch | Total Loss | KL Loss | Brier Loss | Teacher Agreement | Student Acc | Time (s) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for row in distill_data.get("history", []):
            s_acc = f"{row['student_accuracy'] * 100:.1f}%" if row.get("student_accuracy") is not None else "N/A"
            lines.append(
                f"| {row['epoch']} | {row['total_loss']:.5f} | {row['kl_loss']:.5f} | "
                f"{row['brier_loss']:.5f} | {row['teacher_agreement'] * 100:.1f}% | {s_acc} | {row['duration_sec']:.3f} |"
            )
        return self._write_stage(stage_id, title, distill_data, "\n".join(lines))

    def write_calibration_stage(
        self,
        stage_id: str,
        title: str,
        cal_data: dict[str, Any],
    ) -> tuple[Path, Path]:
        lines = [
            "## Post-Hoc Temperature Calibration",
            "",
            f"Validation examples used: `{cal_data['num_val_examples']}`",
            "",
            "| Metric | Before Calibration | After Calibration |",
            "| :--- | :---: | :---: |",
            f"| Temperature (`tau`) | `{cal_data['temperature_before']}` | `{cal_data['temperature_after']}` |",
            f"| NLL (lower is better) | `{cal_data['nll_before']}` | `{cal_data['nll_after']}` |",
            f"| Brier Score (lower is better) | `{cal_data['brier_before']}` | `{cal_data['brier_after']}` |",
            f"| ECE (lower is better) | `{cal_data['ece_before']}` | `{cal_data['ece_after']}` |",
        ]
        return self._write_stage(stage_id, title, cal_data, "\n".join(lines))

    def write_evaluation_stage(
        self,
        stage_id: str,
        title: str,
        eval_reports: list[dict[str, Any]],
    ) -> tuple[Path, Path]:
        lines = [
            "## Semantic Capability, Calibration & Performance Comparison",
            "",
            "| Model | Accuracy | Teacher Agree | KL to Teacher | ECE | Brier | p50 (ms) | Invariance Flip Rate | Max Prob Drift |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in eval_reports:
            acc = f"{r['accuracy'] * 100:.1f}%" if r.get("accuracy") is not None else "N/A"
            agree = f"{r['teacher_top1_agreement'] * 100:.1f}%" if r.get("teacher_top1_agreement") is not None else "N/A"
            kl = f"{r['mean_kl_to_teacher']:.5f}" if r.get("mean_kl_to_teacher") is not None else "N/A"
            ece = f"{r['ece']:.4f}" if r.get("ece") is not None else "N/A"
            brier = f"{r['brier_score']:.4f}" if r.get("brier_score") is not None else "N/A"
            lines.append(
                f"| **{r['model_label']}** | {acc} | {agree} | {kl} | {ece} | {brier} | "
                f"{r['p50_latency_ms']:.2f} | {r['invariance_flip_rate'] * 100:.1f}% | {r['invariance_max_prob_drift']:.2e} |"
            )

        # Selective routing curves
        for r in eval_reports:
            if r.get("selective_coverage"):
                lines.extend(
                    [
                        "",
                        f"### Selective Routing Curve: {r['model_label']}",
                        "",
                        "| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |",
                        "| :---: | :---: | :---: | :---: |",
                    ]
                )
                for pt in r["selective_coverage"]:
                    lines.append(
                        f"| {pt['target_coverage'] * 100:.0f}% | {pt['actual_coverage'] * 100:.1f}% | "
                        f"{pt['num_handled']} | {pt['accuracy'] * 100:.1f}% |"
                    )

        return self._write_stage(stage_id, title, {"models": eval_reports}, "\n".join(lines))

    def write_master_report(self, filename: str = "full_pipeline_report.md") -> Path:
        """Combine links and key highlights from every recorded stage into one master report."""
        out_path = self.output_dir / filename
        lines = [
            "# Qwen4-Jev Surgical Distillation: Full Pipeline Report",
            "",
            f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}_",
            "",
            "## Pipeline Stages",
            "",
            "| Stage | Report | JSON |",
            "| :--- | :--- | :--- |",
        ]
        for s in self.stages:
            md_name = Path(s["markdown_path"]).name
            json_name = Path(s["json_path"]).name
            lines.append(f"| {s['title']} | [{md_name}]({md_name}) | [{json_name}]({json_name}) |")

        lines.append("")
        for s in self.stages:
            md_content = Path(s["markdown_path"]).read_text(encoding="utf-8")
            lines.append("---")
            lines.append("")
            lines.append(md_content.strip())
            lines.append("")

        out_path.write_text("\n".join(lines), encoding="utf-8")
        return out_path
