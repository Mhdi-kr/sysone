# Qwen4-Jev Surgical Distillation: Full Pipeline Report

_Generated: 2026-12-17 12:12:25 UTC_

## Pipeline Stages

| Stage | Report | JSON |
| :--- | :--- | :--- |
| Stage 3: Student Surgery + 4-Layer Fusion (Qwen/Qwen3.5-2B) | [stage_03_student_surgery.md](stage_03_student_surgery.md) | [stage_03_student_surgery.json](stage_03_student_surgery.json) |
| Stage 4: Multi-Task LORA Distillation (Qwen/Qwen3.5-2B) | [stage_04_multitask_distillation.md](stage_04_multitask_distillation.md) | [stage_04_multitask_distillation.json](stage_04_multitask_distillation.json) |
| Stage 5: Post-Hoc Temperature Calibration (choice) | [stage_05_calibration_choice.md](stage_05_calibration_choice.md) | [stage_05_calibration_choice.json](stage_05_calibration_choice.json) |
| Stage 5: Post-Hoc Temperature Calibration (score) | [stage_05_calibration_score.md](stage_05_calibration_score.md) | [stage_05_calibration_score.json](stage_05_calibration_score.json) |
| Stage 5: Post-Hoc Temperature Calibration (noul) | [stage_05_calibration_noul.md](stage_05_calibration_noul.md) | [stage_05_calibration_noul.json](stage_05_calibration_noul.json) |
| Stage 6: Multi-Task Evaluation Across All 5 Benchmarks (Before vs v2) | [stage_06_multitask_evaluation.md](stage_06_multitask_evaluation.md) | [stage_06_multitask_evaluation.json](stage_06_multitask_evaluation.json) |

---

# Stage 3: Student Surgery + 4-Layer Fusion (Qwen/Qwen3.5-2B)

_Generated: 2026-12-17 11:06:47 UTC_

## Surgery Summary

| Metric | Value |
| :--- | :--- |
| Original Model Class | `Qwen3_5ForCausalLM` |
| Extracted Text Backbone | `Qwen3_5TextModel` |
| Parameters Before | `1,881,825,088` |
| Backbone Parameters After | `1,881,825,088` |
| Jev Head Parameters | `1,054,921` |
| Total Parameters After | `1,882,880,009` |
| Parameters Removed | `0` (0.0%) |
| Stripped Modules | `lm_head` |
| `embed_tokens` Preserved | `True` |
| Zero-Shot Probe Init | `True` (`Yes` vs `No`) |

---

# Stage 4: Multi-Task LORA Distillation (Qwen/Qwen3.5-2B)

_Generated: 2026-12-17 12:10:36 UTC_

## Student Surgical Distillation Summary

| Metric | Value |
| :--- | :--- |
| Strategy | `lora` |
| Trainable Parameters | `16,685,257` / `1,898,510,345` (0.8789%) |
| Epochs (Best Val Epoch) | `2` (best: `2`) |
| Loss (Initial -> Final) | `0.812557` -> `0.475089` |
| KL Divergence (Initial -> Final) | `0.705919` -> `0.396525` |
| Teacher Top-1 Agreement (Initial -> Final) | `70.5%` -> `86.7%` |
| Total Training Time | `3734.2203 s` |

## Per-Epoch Trajectory

| Epoch | Total Loss | KL Loss | Brier Loss | Teacher Agreement | Student Acc | Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.81256 | 0.70592 | 0.08686 | 70.5% | 53.1% | 1870.700 |
| 2 | 0.47509 | 0.39653 | 0.04438 | 86.7% | 66.4% | 1863.412 |

---

# Stage 5: Post-Hoc Temperature Calibration (choice)

_Generated: 2026-12-17 12:11:01 UTC_

## Post-Hoc Temperature Calibration

Validation examples used: `60`

| Metric | Before Calibration | After Calibration |
| :--- | :---: | :---: |
| Temperature (`tau`) | `0.9945` | `0.8873` |
| NLL (lower is better) | `0.5487` | `0.5455` |
| Brier Score (lower is better) | `0.2771` | `0.2719` |
| ECE (lower is better) | `0.1755` | `0.1271` |

---

# Stage 5: Post-Hoc Temperature Calibration (score)

_Generated: 2026-12-17 12:11:11 UTC_

## Post-Hoc Temperature Calibration

Validation examples used: `20`

| Metric | Before Calibration | After Calibration |
| :--- | :---: | :---: |
| Temperature (`tau`) | `0.9946` | `1.6739` |
| NLL (lower is better) | `1.7033` | `1.635` |
| Brier Score (lower is better) | `0.8412` | `0.7911` |
| ECE (lower is better) | `0.3561` | `0.2054` |

---

# Stage 5: Post-Hoc Temperature Calibration (noul)

_Generated: 2026-12-17 12:11:18 UTC_

## Post-Hoc Temperature Calibration

Validation examples used: `20`

| Metric | Before Calibration | After Calibration |
| :--- | :---: | :---: |
| Temperature (`tau`) | `1.0148` | `1.1272` |
| NLL (lower is better) | `0.6511` | `0.6506` |
| Brier Score (lower is better) | `0.2313` | `0.2308` |
| ECE (lower is better) | `0.0` | `0.0` |

---

# Stage 6: Multi-Task Evaluation Across All 5 Benchmarks (Before vs v2)

_Generated: 2026-12-17 12:12:25 UTC_

## Semantic Capability, Calibration & Performance Comparison

| Model | Accuracy | Teacher Agree | KL to Teacher | ECE | Brier | p50 (ms) | Invariance Flip Rate | Max Prob Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **arc · Before** | 60.0% | 63.3% | 0.65475 | 0.2668 | 0.6420 | 297.66 | 0.0% | 0.00e+00 |
| **ag_news · Before** | 83.3% | 96.7% | 0.59697 | 0.3546 | 0.4176 | 369.76 | 0.0% | 0.00e+00 |
| **mnli · Before** | 30.0% | 53.3% | 0.30522 | 0.1482 | 0.6779 | 318.77 | 0.0% | 0.00e+00 |
| **boolq · Before** | 80.0% | 70.0% | 0.67200 | 0.4428 | 0.2031 | 248.72 | 0.0% | 0.00e+00 |
| **stsb · Before** | 20.0% | 26.7% | 0.81490 | 0.2638 | 0.7982 | 411.40 | 0.0% | 0.00e+00 |
| **arc · v2 Distilled** | 70.0% | 80.0% | 0.47253 | 0.2375 | 0.5104 | 380.33 | 0.0% | 0.00e+00 |
| **ag_news · v2 Distilled** | 86.7% | 100.0% | 0.05813 | 0.1539 | 0.2690 | 449.23 | 0.0% | 1.20e-07 |
| **mnli · v2 Distilled** | 60.0% | 56.7% | 0.32552 | 0.2339 | 0.4593 | 404.87 | 0.0% | 6.00e-08 |
| **boolq · v2 Distilled** | 76.7% | 66.7% | 0.67944 | 0.3762 | 0.1647 | 322.31 | 0.0% | 0.00e+00 |
| **stsb · v2 Distilled** | 36.7% | 50.0% | 0.70171 | 0.2145 | 0.7258 | 504.52 | 0.0% | 3.00e-08 |

### Selective Routing Curve: arc · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 66.7% |
| 70% | 70.0% | 21 | 66.7% |
| 85% | 86.7% | 26 | 61.5% |
| 100% | 100.0% | 30 | 60.0% |

### Selective Routing Curve: ag_news · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 100.0% |
| 70% | 70.0% | 21 | 85.7% |
| 85% | 86.7% | 26 | 84.6% |
| 100% | 100.0% | 30 | 83.3% |

### Selective Routing Curve: mnli · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 26.7% |
| 70% | 70.0% | 21 | 33.3% |
| 85% | 86.7% | 26 | 34.6% |
| 100% | 100.0% | 30 | 30.0% |

### Selective Routing Curve: boolq · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 86.7% |
| 70% | 70.0% | 21 | 81.0% |
| 85% | 86.7% | 26 | 80.8% |
| 100% | 100.0% | 30 | 80.0% |

### Selective Routing Curve: stsb · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 40.0% |
| 70% | 70.0% | 21 | 28.6% |
| 85% | 86.7% | 26 | 23.1% |
| 100% | 100.0% | 30 | 20.0% |

### Selective Routing Curve: arc · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 66.7% |
| 70% | 70.0% | 21 | 71.4% |
| 85% | 86.7% | 26 | 73.1% |
| 100% | 100.0% | 30 | 70.0% |

### Selective Routing Curve: ag_news · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 86.7% |
| 70% | 70.0% | 21 | 90.5% |
| 85% | 86.7% | 26 | 88.5% |
| 100% | 100.0% | 30 | 86.7% |

### Selective Routing Curve: mnli · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 80.0% |
| 70% | 70.0% | 21 | 81.0% |
| 85% | 86.7% | 26 | 69.2% |
| 100% | 100.0% | 30 | 60.0% |

### Selective Routing Curve: boolq · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 86.7% |
| 70% | 70.0% | 21 | 76.2% |
| 85% | 86.7% | 26 | 73.1% |
| 100% | 100.0% | 30 | 76.7% |

### Selective Routing Curve: stsb · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 15 | 60.0% |
| 70% | 70.0% | 21 | 52.4% |
| 85% | 86.7% | 26 | 42.3% |
| 100% | 100.0% | 30 | 36.7% |
