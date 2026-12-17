"""Full TypeSafe Jev primitive schema: Choice, Score, Noul, and Multi-Question payloads."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

PrimitiveType = Literal["choice", "score", "noul"]


@dataclass
class ChoiceQuestion:
    """Unordered discrete selection from a set of options (list or name->description map)."""

    instructions: str
    criteria: list[str] | dict[str, str]
    type: Literal["choice"] = "choice"

    def normalized_criteria(self) -> list[tuple[str, str]]:
        """Return ordered `(label, description)` pairs."""
        if isinstance(self.criteria, dict):
            return [(str(k), str(v)) for k, v in self.criteria.items()]
        return [(str(opt), str(opt)) for opt in self.criteria]


@dataclass
class ScoreQuestion:
    """Ordered rubric/spectrum evaluation returning expected score, legend, and distribution."""

    instructions: str
    criteria: list[str] | dict[str, str]
    values: list[float] | None = None
    type: Literal["score"] = "score"

    def normalized_criteria(self) -> list[tuple[str, str, float]]:
        """Return ordered `(label, description, numeric_value)` tuples."""
        if isinstance(self.criteria, dict):
            items = [(str(k), str(v)) for k, v in self.criteria.items()]
        else:
            items = [(str(opt), str(opt)) for opt in self.criteria]

        n = len(items)
        if n == 0:
            raise ValueError("ScoreQuestion requires at least one rubric level.")

        if self.values is not None:
            if len(self.values) != n:
                raise ValueError(f"ScoreQuestion.values length ({len(self.values)}) != criteria length ({n}).")
            nums = [float(v) for v in self.values]
        else:
            # Default evenly spaced scale in [0.0, 1.0] (or [0.0] if single item)
            nums = [round(i / max(n - 1, 1), 6) for i in range(n)]

        return [(lbl, desc, val) for (lbl, desc), val in zip(items, nums)]


@dataclass
class NoulQuestion:
    """Binary yes/no proposition returning a calibrated probability in [0, 1]."""

    instructions: str
    threshold: float = 0.5
    type: Literal["noul"] = "noul"


JevQuestion = ChoiceQuestion | ScoreQuestion | NoulQuestion


def parse_question(spec: dict[str, Any] | JevQuestion) -> JevQuestion:
    """Parse a Jev API dict (`{"type": "choice"|"score"|"noul", ...}`) into a typed question."""
    if isinstance(spec, (ChoiceQuestion, ScoreQuestion, NoulQuestion)):
        return spec
    if not isinstance(spec, dict) or "type" not in spec:
        raise ValueError(f"Question spec must be a JevQuestion or dict with 'type', got: {spec!r}")

    q_type = spec["type"]
    instructions = str(spec.get("instructions", ""))
    if q_type == "choice":
        return ChoiceQuestion(instructions=instructions, criteria=spec["criteria"])
    if q_type == "score":
        return ScoreQuestion(
            instructions=instructions,
            criteria=spec["criteria"],
            values=spec.get("values"),
        )
    if q_type == "noul":
        return NoulQuestion(
            instructions=instructions,
            threshold=float(spec.get("threshold", 0.5)),
        )
    raise ValueError(f"Unsupported Jev primitive type: {q_type!r}. Expected 'choice', 'score', or 'noul'.")


def parse_questions_payload(
    questions: dict[str, dict[str, Any] | JevQuestion],
) -> dict[str, JevQuestion]:
    return {name: parse_question(spec) for name, spec in questions.items()}


@dataclass
class ChoiceResult:
    type: Literal["choice"]
    choice: str
    chosen_index: int
    probabilities: dict[str, float]
    logits: dict[str, float]
    confidence: float
    entropy: float
    temperature: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScoreResult:
    type: Literal["score"]
    score: float
    selected_level: str
    selected_index: int
    legend: dict[str, float]
    probabilities: dict[str, float]
    logits: dict[str, float]
    confidence: float
    entropy: float
    temperature: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NoulResult:
    type: Literal["noul"]
    noul: float
    value: bool
    logit: float
    confidence: float
    entropy: float
    temperature: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


JevPrimitiveResult = ChoiceResult | ScoreResult | NoulResult


@dataclass
class MultiDecisionResult:
    """Response from evaluating multiple Jev primitives in one shared-prefix pass."""

    results: dict[str, JevPrimitiveResult] = field(default_factory=dict)
    num_questions: int = 0
    num_total_branches: int = 0
    prefill_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefill_count": self.prefill_count,
            "num_questions": self.num_questions,
            "num_total_branches": self.num_total_branches,
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }
