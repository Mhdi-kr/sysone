"""Configuration dataclasses for Qwen4-Jev decision heads and serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

PoolingType = Literal["last", "attention"]
ScoringMode = Literal["prefix_cache", "masked_pack"]
DecisionMode = Literal["choice", "score", "noul", "proposition"]


@dataclass
class JevHeadConfig:
    """Configuration for `JevDecisionHead` and its decision scoring protocol.

    Saved alongside `head.safetensors` as `decision_config.json`.
    """

    hidden_size: int
    head_dim: int = 256
    num_fusion_layers: int = 1
    pooling: PoolingType = "last"
    use_residual_mlp: bool = True
    dropout: float = 0.0
    init_temperature: float = 1.0
    scoring_mode: ScoringMode = "prefix_cache"
    positive_token: str = "Yes"
    negative_token: str = "No"
    probe_suffix: str = "\nIs this option the single best answer? Answer Yes or No.\nAnswer:"
    score_suffix: str = "\nDoes this rating best match the context? Answer Yes or No.\nAnswer:"
    noul_suffix: str = "\nAnswer Yes or No.\nAnswer:"
    base_model_name_or_path: str | None = None
    model_family: str = "qwen"
    stripped_modules: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["stripped_modules"] = list(self.stripped_modules)
        return data

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: dict) -> JevHeadConfig:
        payload = dict(data)
        if "stripped_modules" in payload and isinstance(payload["stripped_modules"], list):
            payload["stripped_modules"] = tuple(payload["stripped_modules"])
        return cls(**payload)

    @classmethod
    def from_json(cls, path: str | Path) -> JevHeadConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
