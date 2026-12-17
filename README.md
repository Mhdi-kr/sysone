# SysOne

**SysOne** is an open-source System-One decision engine that surgically replaces a causal/multimodal LLM's `lm_head` (and strips `visual` + `mtp` modules) with a lightweight, choice-order-invariant **decision head** supporting **`choice`**, **`score`**, and **`noul`** primitives in a single shared-prefix forward pass.

- **Interactive Demo & Visual Explainer:** https://mhdi-kr.github.io/sysone/
- **End-to-End Lifecycle Animation:** https://mhdi-kr.github.io/sysone/story.html
- **Pre-trained 0.8B Checkpoint:** https://huggingface.co/mhdi-kr/sysone-qwen3.5-0.8b-head ([Benchmark Report](benchmarks/qwen3.5-0.8b/eval_report.md))
- **Pre-trained 2B Checkpoint:** https://huggingface.co/mhdi-kr/sysone-qwen3.5-2b-head ([Benchmark Report](benchmarks/qwen3.5-2b/eval_report.md))

## Adapt to Your Own Domain in 3 Steps

### 1. Prepare a `.jsonl` or `.csv` file
Start from [examples/domain_template.jsonl](examples/domain_template.jsonl). Each row needs only `state` and `options` (`label` is optional if you use an Ollama teacher!):

```json
{"state": "Customer says: My card was charged twice.", "options": ["billing", "logistics", "support"], "mode": "choice", "label": "billing"}
{"state": "User post contains SSN 123-45-6789.", "options": ["Does this contain PII?"], "mode": "noul", "label": true}
{"state": "Checkout throws 500 in production.", "options": ["low", "medium", "high", "critical"], "mode": "score", "label": "critical"}
```

### 2. Train with `sysone-adapt` (one command)

**Option A — Labeled data (no teacher LLM needed):**
```bash
uv run sysone-adapt \
  --data examples/domain_template.jsonl \
  --student-model Qwen/Qwen3.5-0.8B \
  --strategy lora --epochs 3 --output-dir my_domain_model
```

**Option B — Unlabeled data + Ollama teacher (`qwen4:latest`):**
```bash
uv run sysone-adapt \
  --data my_unlabeled_tickets.jsonl \
  --ollama-url http://192.168.0.2:11434 --ollama-model qwen4:latest \
  --student-model Qwen/Qwen3.5-2B \
  --strategy lora --epochs 2 --output-dir my_domain_model --no-proxy
```

This automatically splits train/val/test, performs surgery, trains DeltaNet + Attention + MLP LoRA + 4-layer fusion, calibrates per-primitive temperatures, writes a full Markdown evaluation report (`my_domain_model/full_pipeline_report.md`), and saves `my_domain_model/model/`.

### 3. Serve Your Domain Model (`POST /v1/decide` + Playground UI)
```bash
uv run sysone-serve \
  --model Qwen/Qwen3.5-2B \
  --head-dir my_domain_model/model \
  --port 8765
```

## Development & Tests
```bash
uv sync --extra dev
uv run pytest
```
