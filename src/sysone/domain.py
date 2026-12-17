"""Dead-simple domain adaptation utilities: JSONL/CSV loader, auto-split, and supervised/teacher training."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

from sysone.config import DecisionMode
from sysone.distill import DecisionExample, TeacherSoftTarget


def _parse_label(raw_label: Any, options: list[str], mode: DecisionMode) -> int | None:
    if raw_label is None or raw_label == "":
        return None
    if isinstance(raw_label, bool):
        return 1 if raw_label else 0
    if isinstance(raw_label, int):
        return raw_label
    text = str(raw_label).strip()
    if mode in ("noul", "proposition"):
        low = text.lower()
        if low in ("1", "true", "yes", "y"):
            return 1
        if low in ("0", "false", "no", "n"):
            return 0
    if text.isdigit():
        return int(text)
    # Match option string (exact or prefix before ":")
    for idx, opt in enumerate(options):
        if opt == text or opt.split(":")[0].strip() == text:
            return idx
    raise ValueError(f"Could not map label {raw_label!r} to options {options!r}")


def _row_to_example(row: dict[str, Any], idx: int) -> DecisionExample:
    state = str(row.get("state") or row.get("text") or row.get("input") or "").strip()
    if not state:
        raise ValueError(f"Row {idx} is missing a non-empty 'state' (or 'text'/'input') field.")

    raw_opts = row.get("options") or row.get("criteria")
    if raw_opts is None and row.get("instructions"):
        raw_opts = [str(row["instructions"])]
    if isinstance(raw_opts, str):
        # Support JSON array or pipe-separated CSV column: "billing|logistics|support"
        stripped = raw_opts.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            raw_opts = json.loads(stripped)
        else:
            raw_opts = [part.strip() for part in stripped.split("|") if part.strip()]

    if isinstance(raw_opts, dict):
        options = [f"{k}: {v}" for k, v in raw_opts.items()]
    elif isinstance(raw_opts, list):
        options = [str(o) for o in raw_opts]
    else:
        raise ValueError(f"Row {idx} must provide 'options' (list/dict/pipe-separated string) or 'instructions'.")

    if not options:
        raise ValueError(f"Row {idx} has empty options.")

    raw_mode = str(row.get("mode") or row.get("type") or "").strip().lower()
    if raw_mode in ("choice", "score", "noul", "proposition"):
        mode: DecisionMode = raw_mode  # type: ignore[assignment]
    else:
        mode = "noul" if len(options) == 1 else "choice"

    label = _parse_label(row.get("label"), options, mode)
    ex_id = str(row.get("id") or row.get("example_id") or f"domain_{idx:04d}")
    return DecisionExample(state=state, options=options, label=label, mode=mode, example_id=ex_id)


def load_domain_dataset(path: str | Path) -> list[DecisionExample]:
    """Load a custom domain dataset from `.jsonl`, `.json`, or `.csv`."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Dataset file not found: {src}")

    rows: list[dict[str, Any]] = []
    suffix = src.suffix.lower()
    if suffix == ".jsonl":
        for line in src.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    elif suffix == ".json":
        parsed = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(parsed, list):
            raise ValueError("JSON dataset must be a list of objects.")
        rows = parsed
    elif suffix == ".csv":
        with src.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported file format {suffix!r}. Use .jsonl, .json, or .csv.")

    return [_row_to_example(r, i) for i, r in enumerate(rows)]


def split_domain_dataset(
    examples: list[DecisionExample],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    """Shuffle and split examples into `(train, val, test)` with safe minimums for small files."""
    items = list(examples)
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    if n < 3:
        return items, items, items

    n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
    n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1 if n >= 3 else 0

    n_train = n - n_val - n_test
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


def examples_to_supervised_targets(
    examples: list[DecisionExample],
    label_smoothing: float = 0.05,
) -> list[TeacherSoftTarget]:
    """Convert labeled `DecisionExample`s directly into `TeacherSoftTarget`s (no teacher LLM needed)."""
    eps = min(max(float(label_smoothing), 0.0), 0.4)
    targets: list[TeacherSoftTarget] = []

    for ex in examples:
        if ex.label is None:
            raise ValueError(
                f"Example {ex.example_id!r} has no 'label'. Either add labels to your dataset "
                f"or pass --ollama-url / --ollama-model to generate teacher soft targets automatically."
            )
        if ex.mode in ("noul", "proposition") and len(ex.options) == 1:
            p_yes = (1.0 - eps) if ex.label == 1 else eps
            probs = [p_yes]
            logit = math.log(max(p_yes, 1e-6) / max(1.0 - p_yes, 1e-6))
            logits = [logit]
            conf = max(p_yes, 1.0 - p_yes)
            ent = -(p_yes * math.log(max(p_yes, 1e-12)) + (1.0 - p_yes) * math.log(max(1.0 - p_yes, 1e-12)))
            chosen = ex.label
        else:
            k = len(ex.options)
            probs = [eps / max(k - 1, 1) for _ in range(k)]
            probs[ex.label] = 1.0 - eps
            logits = [math.log(max(p, 1e-6)) for p in probs]
            conf = probs[ex.label]
            ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
            chosen = ex.label

        targets.append(
            TeacherSoftTarget(
                state=ex.state,
                options=list(ex.options),
                teacher_probs=probs,
                teacher_logits=logits,
                teacher_chosen_index=chosen,
                teacher_confidence=conf,
                teacher_entropy=ent,
                mode=ex.mode,
                label=ex.label,
                example_id=ex.example_id,
            )
        )
    return targets
