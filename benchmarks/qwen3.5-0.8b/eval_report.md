# Qwen4-Jev Surgical Distillation: Full Pipeline Report

_Generated: 2026-12-16 02:46:36 UTC_

## Pipeline Stages

| Stage | Report | JSON |
| :--- | :--- | :--- |
| Stage 2: Multi-Task Comparative Teacher Labeling (qwen4:latest) | [stage_02_teacher_labeling.md](stage_02_teacher_labeling.md) | [stage_02_teacher_labeling.json](stage_02_teacher_labeling.json) |
| Stage 3: Student Surgery + 4-Layer Fusion (Qwen/Qwen3.5-0.8B) | [stage_03_student_surgery.md](stage_03_student_surgery.md) | [stage_03_student_surgery.json](stage_03_student_surgery.json) |
| Stage 4: Multi-Task LORA Distillation (Qwen/Qwen3.5-0.8B) | [stage_04_multitask_distillation.md](stage_04_multitask_distillation.md) | [stage_04_multitask_distillation.json](stage_04_multitask_distillation.json) |
| Stage 5: Post-Hoc Temperature Calibration (choice) | [stage_05_calibration_choice.md](stage_05_calibration_choice.md) | [stage_05_calibration_choice.json](stage_05_calibration_choice.json) |
| Stage 5: Post-Hoc Temperature Calibration (score) | [stage_05_calibration_score.md](stage_05_calibration_score.md) | [stage_05_calibration_score.json](stage_05_calibration_score.json) |
| Stage 5: Post-Hoc Temperature Calibration (noul) | [stage_05_calibration_noul.md](stage_05_calibration_noul.md) | [stage_05_calibration_noul.json](stage_05_calibration_noul.json) |
| Stage 6: Multi-Task Evaluation Across All 5 Benchmarks (Before vs v2) | [stage_06_multitask_evaluation.md](stage_06_multitask_evaluation.md) | [stage_06_multitask_evaluation.json](stage_06_multitask_evaluation.json) |

---

# Stage 2: Multi-Task Comparative Teacher Labeling (qwen4:latest)

_Generated: 2026-12-16 02:18:43 UTC_

## Teacher Zero-Shot Soft-Label Generation

| Metric | Value |
| :--- | :--- |
| Examples Scored | `200` |
| Total Wall Time | `218.7198 s` |
| Avg Single-Pass Latency | `1093.599 ms` |
| Throughput | `0.91 ex/s` |
| Mean Teacher Confidence | `0.779` |
| Mean Predictive Entropy | `0.5647` |
| Teacher Accuracy (if labeled) | `77.00%` |
| Output JSONL | `reports_v2_multitask/teacher_train_targets.jsonl` |

---

# Stage 3: Student Surgery + 4-Layer Fusion (Qwen/Qwen3.5-0.8B)

_Generated: 2026-12-16 02:20:33 UTC_

## Surgery Summary

| Metric | Value |
| :--- | :--- |
| Original Model Class | `Qwen3_5ForCausalLM` |
| Extracted Text Backbone | `Qwen3_5TextModel` |
| Parameters Before | `752,393,024` |
| Backbone Parameters After | `752,393,024` |
| Jev Head Parameters | `527,561` |
| Total Parameters After | `752,920,585` |
| Parameters Removed | `0` (0.0%) |
| Stripped Modules | `lm_head` |
| `embed_tokens` Preserved | `True` |
| Zero-Shot Probe Init | `True` (`Yes` vs `No`) |

---

# Stage 4: Multi-Task LORA Distillation (Qwen/Qwen3.5-0.8B)

_Generated: 2026-12-16 02:45:39 UTC_

## Student Surgical Distillation Summary

| Metric | Value |
| :--- | :--- |
| Strategy | `lora` |
| Trainable Parameters | `1,068,233` / `753,461,257` (0.1418%) |
| Epochs (Best Val Epoch) | `3` (best: `3`) |
| Loss (Initial -> Final) | `0.524571` -> `0.239271` |
| KL Divergence (Initial -> Final) | `0.50611` -> `0.23349` |
| Teacher Top-1 Agreement (Initial -> Final) | `70.0%` -> `89.0%` |
| Total Training Time | `1449.6299 s` |

## Per-Epoch Trajectory

| Epoch | Total Loss | KL Loss | Brier Loss | Teacher Agreement | Student Acc | Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.52457 | 0.50611 | 0.06381 | 70.0% | 50.5% | 241.391 |
| 2 | 0.36415 | 0.35352 | 0.03751 | 79.0% | 57.0% | 675.164 |
| 3 | 0.23927 | 0.23349 | 0.02094 | 89.0% | 63.0% | 533.019 |

---

# Stage 5: Post-Hoc Temperature Calibration (choice)

_Generated: 2026-12-16 02:45:49 UTC_

## Post-Hoc Temperature Calibration

Validation examples used: `30`

| Metric | Before Calibration | After Calibration |
| :--- | :---: | :---: |
| Temperature (`tau`) | `0.9947` | `0.9777` |
| NLL (lower is better) | `0.7344` | `0.7343` |
| Brier Score (lower is better) | `0.4229` | `0.4228` |
| ECE (lower is better) | `0.2091` | `0.1559` |

---

# Stage 5: Post-Hoc Temperature Calibration (score)

_Generated: 2026-12-16 02:45:53 UTC_

## Post-Hoc Temperature Calibration

Validation examples used: `10`

| Metric | Before Calibration | After Calibration |
| :--- | :---: | :---: |
| Temperature (`tau`) | `0.9967` | `1.0412` |
| NLL (lower is better) | `1.3256` | `1.3251` |
| Brier Score (lower is better) | `0.7562` | `0.7513` |
| ECE (lower is better) | `0.3062` | `0.3015` |

---

# Stage 5: Post-Hoc Temperature Calibration (noul)

_Generated: 2026-12-16 02:45:56 UTC_

## Post-Hoc Temperature Calibration

Validation examples used: `10`

| Metric | Before Calibration | After Calibration |
| :--- | :---: | :---: |
| Temperature (`tau`) | `1.0042` | `0.5992` |
| NLL (lower is better) | `0.5797` | `0.5637` |
| Brier Score (lower is better) | `0.2003` | `0.2008` |
| ECE (lower is better) | `0.0` | `0.0` |

---

# Stage 6: Multi-Task Evaluation Across All 5 Benchmarks (Before vs v2)

_Generated: 2026-12-16 02:46:36 UTC_

## Semantic Capability, Calibration & Performance Comparison

| Model | Accuracy | Teacher Agree | KL to Teacher | ECE | Brier | p50 (ms) | Invariance Flip Rate | Max Prob Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **arc · Before** | 55.0% | 55.0% | 0.75220 | 0.4012 | 0.7117 | 258.06 | 0.0% | 0.00e+00 |
| **ag_news · Before** | 40.0% | 35.0% | 1.12769 | 0.2258 | 0.7289 | 272.22 | 0.0% | 0.00e+00 |
| **mnli · Before** | 30.0% | 35.0% | 0.40768 | 0.0597 | 0.6703 | 292.75 | 0.0% | 3.00e-08 |
| **boolq · Before** | 60.0% | 70.0% | 0.87689 | 0.4194 | 0.2986 | 467.00 | 0.0% | 0.00e+00 |
| **stsb · Before** | 15.0% | 25.0% | 0.99025 | 0.0741 | 0.8350 | 326.77 | 0.0% | 3.00e-08 |
| **arc · v2 Distilled** | 45.0% | 45.0% | 0.65402 | 0.2285 | 0.6171 | 288.86 | 0.0% | 3.00e-08 |
| **ag_news · v2 Distilled** | 80.0% | 90.0% | 0.17160 | 0.2340 | 0.2935 | 398.64 | 0.0% | 0.00e+00 |
| **mnli · v2 Distilled** | 70.0% | 65.0% | 0.25146 | 0.2318 | 0.4380 | 275.26 | 0.0% | 6.00e-08 |
| **boolq · v2 Distilled** | 90.0% | 70.0% | 0.78111 | 0.2400 | 0.1037 | 299.00 | 0.0% | 0.00e+00 |
| **stsb · v2 Distilled** | 45.0% | 65.0% | 0.30761 | 0.2302 | 0.6968 | 329.26 | 0.0% | 0.00e+00 |

### Selective Routing Curve: arc · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 80.0% |
| 70% | 70.0% | 14 | 78.6% |
| 85% | 85.0% | 17 | 64.7% |
| 100% | 100.0% | 20 | 55.0% |

### Selective Routing Curve: ag_news · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 60.0% |
| 70% | 70.0% | 14 | 50.0% |
| 85% | 85.0% | 17 | 47.1% |
| 100% | 100.0% | 20 | 40.0% |

### Selective Routing Curve: mnli · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 30.0% |
| 70% | 70.0% | 14 | 35.7% |
| 85% | 85.0% | 17 | 29.4% |
| 100% | 100.0% | 20 | 30.0% |

### Selective Routing Curve: boolq · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 70.0% |
| 70% | 70.0% | 14 | 64.3% |
| 85% | 85.0% | 17 | 64.7% |
| 100% | 100.0% | 20 | 60.0% |

### Selective Routing Curve: stsb · Before

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 20.0% |
| 70% | 70.0% | 14 | 21.4% |
| 85% | 85.0% | 17 | 17.6% |
| 100% | 100.0% | 20 | 15.0% |

### Selective Routing Curve: arc · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 40.0% |
| 70% | 70.0% | 14 | 42.9% |
| 85% | 85.0% | 17 | 47.1% |
| 100% | 100.0% | 20 | 45.0% |

### Selective Routing Curve: ag_news · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 100.0% |
| 70% | 70.0% | 14 | 85.7% |
| 85% | 85.0% | 17 | 82.3% |
| 100% | 100.0% | 20 | 80.0% |

### Selective Routing Curve: mnli · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 90.0% |
| 70% | 70.0% | 14 | 78.6% |
| 85% | 85.0% | 17 | 76.5% |
| 100% | 100.0% | 20 | 70.0% |

### Selective Routing Curve: boolq · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 90.0% |
| 70% | 70.0% | 14 | 85.7% |
| 85% | 85.0% | 17 | 88.2% |
| 100% | 100.0% | 20 | 90.0% |

### Selective Routing Curve: stsb · v2 Distilled

| Target Coverage | Actual Coverage | Handled by Jev | Accuracy on Handled |
| :---: | :---: | :---: | :---: |
| 50% | 50.0% | 10 | 50.0% |
| 70% | 70.0% | 14 | 42.9% |
| 85% | 85.0% | 17 | 35.3% |
| 100% | 100.0% | 20 | 45.0% |
