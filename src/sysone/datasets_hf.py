"""Real Hugging Face dataset loaders mapped to Jev decision primitives (`choice`, `score`, `noul`)."""

from __future__ import annotations

from typing import Literal

from datasets import load_dataset

from sysone.distill import DecisionExample

SupportedHFDataset = Literal["ag_news", "arc", "mnli", "boolq", "stsb"]


def _load_ag_news(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    ds = load_dataset("fancyzhx/ag_news")
    options = [
        "World (international politics, diplomacy, global affairs)",
        "Sports (games, athletes, leagues, tournaments)",
        "Business (markets, companies, economy, finance)",
        "Sci/Tech (science, technology, software, space, research)",
    ]

    def convert(split_ds, prefix: str, limit: int) -> list[DecisionExample]:
        sub = split_ds.shuffle(seed=seed).select(range(min(limit, len(split_ds))))
        return [
            DecisionExample(
                state=f"Classify the news article into the single best category.\nArticle: {row['text'][:500]}",
                options=list(options),
                label=int(row["label"]),
                mode="choice",
                example_id=f"ag_news_{prefix}_{i:04d}",
            )
            for i, row in enumerate(sub)
        ]

    train_full = convert(ds["train"], "train", train_size + val_size)
    train = train_full[:train_size]
    val = train_full[train_size : train_size + val_size]
    test = convert(ds["test"], "test", test_size)
    return train, val, test


def _load_arc_challenge(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    def convert(split_ds, prefix: str, limit: int) -> list[DecisionExample]:
        sub = split_ds.shuffle(seed=seed)
        out: list[DecisionExample] = []
        for i, row in enumerate(sub):
            if len(out) >= limit:
                break
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            ans_key = str(row["answerKey"])
            if ans_key not in labels or len(texts) < 2:
                continue
            ans_idx = labels.index(ans_key)
            out.append(
                DecisionExample(
                    state=f"Answer the science question by selecting the single correct option.\nQuestion: {row['question']}",
                    options=texts,
                    label=ans_idx,
                    mode="choice",
                    example_id=f"arc_{prefix}_{i:04d}",
                )
            )
        return out

    train = convert(ds["train"], "train", train_size)
    val = convert(ds["validation"], "val", val_size)
    test = convert(ds["test"], "test", test_size)
    return train, val, test


def _load_mnli(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    ds = load_dataset("nyu-mll/glue", "mnli")
    options = [
        "Entailment (the hypothesis logically follows from the premise)",
        "Neutral (the hypothesis is neither entailed nor contradicted by the premise)",
        "Contradiction (the hypothesis contradicts the premise)",
    ]

    def convert(split_ds, prefix: str, limit: int) -> list[DecisionExample]:
        sub = split_ds.shuffle(seed=seed).select(range(min(limit, len(split_ds))))
        return [
            DecisionExample(
                state=(
                    f"Determine the logical relationship between the Premise and Hypothesis.\n"
                    f"Premise: {row['premise'][:350]}\n"
                    f"Hypothesis: {row['hypothesis'][:250]}"
                ),
                options=list(options),
                label=int(row["label"]),
                mode="choice",
                example_id=f"mnli_{prefix}_{i:04d}",
            )
            for i, row in enumerate(sub)
        ]

    train = convert(ds["train"], "train", train_size)
    val_full = convert(ds["validation_matched"], "val", val_size + test_size)
    val = val_full[:val_size]
    test = val_full[val_size : val_size + test_size]
    return train, val, test


def _load_boolq(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    ds = load_dataset("google/boolq")

    def convert(split_ds, prefix: str, limit: int) -> list[DecisionExample]:
        sub = split_ds.shuffle(seed=seed).select(range(min(limit, len(split_ds))))
        return [
            DecisionExample(
                state=f"Passage: {row['passage'][:450]}",
                options=[f"{row['question']}?"],
                label=1 if bool(row["answer"]) else 0,
                mode="noul",
                example_id=f"boolq_{prefix}_{i:04d}",
            )
            for i, row in enumerate(sub)
        ]

    train_full = convert(ds["train"], "train", train_size + val_size)
    train = train_full[:train_size]
    val = train_full[train_size : train_size + val_size]
    test = convert(ds["validation"], "test", test_size)
    return train, val, test


def _load_stsb(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    ds = load_dataset("nyu-mll/glue", "stsb")
    rubric = [
        "0 - Completely dissimilar (unrelated topics)",
        "1 - Not equivalent, barely related",
        "2 - Not equivalent, shares some details",
        "3 - Roughly equivalent, some important differences",
        "4 - Mostly equivalent, minor differences",
        "5 - Completely equivalent in meaning",
    ]

    def convert(split_ds, prefix: str, limit: int) -> list[DecisionExample]:
        sub = split_ds.shuffle(seed=seed).select(range(min(limit, len(split_ds))))
        return [
            DecisionExample(
                state=(
                    f"Rate the semantic similarity between Sentence 1 and Sentence 2.\n"
                    f"Sentence 1: {row['sentence1']}\n"
                    f"Sentence 2: {row['sentence2']}"
                ),
                options=list(rubric),
                label=max(0, min(5, int(round(float(row["label"]))))),
                mode="score",
                example_id=f"stsb_{prefix}_{i:04d}",
            )
            for i, row in enumerate(sub)
        ]

    train = convert(ds["train"], "train", train_size)
    val_full = convert(ds["validation"], "val", val_size + test_size)
    val = val_full[:val_size]
    test = val_full[val_size : val_size + test_size]
    return train, val, test


def load_hf_decision_dataset(
    name: SupportedHFDataset,
    train_size: int = 40,
    val_size: int = 16,
    test_size: int = 24,
    seed: int = 42,
) -> tuple[list[DecisionExample], list[DecisionExample], list[DecisionExample]]:
    """Load a real Hugging Face dataset formatted as `(train, val, test)` Jev `DecisionExample`s."""
    loaders = {
        "ag_news": _load_ag_news,
        "arc": _load_arc_challenge,
        "mnli": _load_mnli,
        "boolq": _load_boolq,
        "stsb": _load_stsb,
    }
    if name not in loaders:
        raise ValueError(f"Unknown hf_dataset {name!r}. Choose from: {sorted(loaders.keys())}")
    return loaders[name](train_size=train_size, val_size=val_size, test_size=test_size, seed=seed)


def load_multitask_hf_dataset(
    datasets: tuple[SupportedHFDataset, ...] = ("arc", "ag_news", "mnli", "boolq", "stsb"),
    train_per_task: int = 80,
    val_per_task: int = 16,
    test_per_task: int = 24,
    seed: int = 42,
) -> tuple[list[DecisionExample], list[DecisionExample], dict[str, list[DecisionExample]]]:
    """Load and interleave multiple HF datasets across `choice`, `noul`, and `score`.

    Returns:
        `(combined_train, combined_val, test_by_task)`
    """
    import random

    rng = random.Random(seed)
    train_all: list[DecisionExample] = []
    val_all: list[DecisionExample] = []
    test_by_task: dict[str, list[DecisionExample]] = {}

    for name in datasets:
        tr, va, te = load_hf_decision_dataset(
            name=name,
            train_size=train_per_task,
            val_size=val_per_task,
            test_size=test_per_task,
            seed=seed,
        )
        train_all.extend(tr)
        val_all.extend(va)
        test_by_task[name] = te

    rng.shuffle(train_all)
    rng.shuffle(val_all)
    return train_all, val_all, test_by_task
