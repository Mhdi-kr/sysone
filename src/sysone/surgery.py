"""Model surgery utilities for stripping Qwen4 / small Qwen heads and attaching Jev."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from sysone.config import JevHeadConfig
from sysone.head import JevDecisionHead


@dataclass
class SurgeryReport:
    """Audit report produced whenever a model undergoes Jev head surgery."""

    model_class: str
    backbone_class: str
    params_before: int
    params_after_backbone: int
    params_jev_head: int
    params_after_total: int
    params_removed: int
    reduction_pct: float
    stripped_modules: list[str]
    zero_shot_initialized: bool
    positive_token: str | None = None
    negative_token: str | None = None
    positive_token_id: int | None = None
    negative_token_id: int | None = None
    embed_tokens_preserved: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _resolve_single_token_id(tokenizer: Any, token_text: str) -> int:
    """Resolve a probe token string to a single token ID."""
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(token_text, add_special_tokens=False)
    else:
        ids = tokenizer(token_text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"Tokenizer produced empty token IDs for probe token {token_text!r}")
    return int(ids[0])


def _find_lm_head(model: nn.Module) -> nn.Module | None:
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Module):
        return model.lm_head
    if hasattr(model, "get_output_embeddings"):
        out_emb = model.get_output_embeddings()
        if isinstance(out_emb, nn.Module):
            return out_emb
    return None


def extract_probe_vector_from_lm_head(
    model: nn.Module,
    tokenizer: Any | None = None,
    positive_token: str = "Yes",
    negative_token: str = "No",
    positive_token_id: int | None = None,
    negative_token_id: int | None = None,
) -> tuple[torch.Tensor, float, int, int]:
    """Extract the zero-shot linear probe `lm_head[pos] - lm_head[neg]` before surgery.

    Returns:
        `(weight_diff [hidden_size], bias_diff, pos_id, neg_id)`
    """
    lm_head = _find_lm_head(model)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ValueError("Model does not have an `lm_head` with a `weight` tensor.")

    if positive_token_id is None:
        if tokenizer is None:
            raise ValueError("Provide either `tokenizer` or explicit `positive_token_id`.")
        positive_token_id = _resolve_single_token_id(tokenizer, positive_token)
    if negative_token_id is None:
        if tokenizer is None:
            raise ValueError("Provide either `tokenizer` or explicit `negative_token_id`.")
        negative_token_id = _resolve_single_token_id(tokenizer, negative_token)

    with torch.no_grad():
        weight = lm_head.weight.detach()
        weight_diff = (weight[positive_token_id] - weight[negative_token_id]).clone().float()
        bias_diff = 0.0
        if getattr(lm_head, "bias", None) is not None:
            bias = lm_head.bias.detach()
            bias_diff = float((bias[positive_token_id] - bias[negative_token_id]).item())

    return weight_diff, bias_diff, int(positive_token_id), int(negative_token_id)


def _untie_embeddings_safely(model: nn.Module, backbone: nn.Module) -> None:
    """Ensure `embed_tokens` owns its own tensor storage before deleting `lm_head`."""
    lm_head = _find_lm_head(model)
    embed = getattr(backbone, "embed_tokens", None)
    if embed is None and hasattr(backbone, "get_input_embeddings"):
        embed = backbone.get_input_embeddings()

    if (
        lm_head is not None
        and embed is not None
        and hasattr(lm_head, "weight")
        and hasattr(embed, "weight")
        and lm_head.weight.data_ptr() == embed.weight.data_ptr()
    ):
        embed.weight = nn.Parameter(embed.weight.detach().clone())

    for cfg in (getattr(model, "config", None), getattr(backbone, "config", None)):
        if cfg is not None and hasattr(cfg, "tie_word_embeddings"):
            cfg.tie_word_embeddings = False


def extract_text_backbone(model: nn.Module) -> tuple[nn.Module, list[str], int]:
    """Strip `visual`, `lm_head`, and `mtp` modules and return the text-only backbone.

    Handles:
      - `Qwen4ForConditionalGeneration` / `Qwen4MoeForConditionalGeneration` (`model.language_model` + `model.visual`)
      - `Qwen4ForCausalLM` / `Qwen4MoeForCausalLM` (`model` + `lm_head` + optional `mtp`)
      - `Qwen3ForCausalLM` / `Qwen2ForCausalLM` (`model` + `lm_head`)
      - Raw text backbones (`Qwen4TextModel` / `Qwen3Model` / `Qwen2Model`)

    Returns:
        `(text_backbone, stripped_module_names, params_before)`
    """
    params_before = count_parameters(model)
    stripped: list[str] = []

    # Locate the inner text backbone across Qwen4 multimodal, causal LM, and raw models
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        backbone = inner.language_model
        if hasattr(inner, "visual") and inner.visual is not None:
            stripped.append("model.visual")
            inner.visual = None
    elif hasattr(model, "language_model"):
        backbone = model.language_model
        if hasattr(model, "visual") and model.visual is not None:
            stripped.append("visual")
            model.visual = None
    elif inner is not None and isinstance(inner, nn.Module):
        backbone = inner
    else:
        backbone = model

    # Protect embed_tokens before deleting lm_head
    _untie_embeddings_safely(model, backbone)

    # Strip lm_head, visual, and MTP modules on outer wrapper and backbone
    for target_name, target_obj in (("root", model), ("model", inner), ("backbone", backbone)):
        if target_obj is None:
            continue
        for attr in ("lm_head", "visual", "vision_tower", "mtp", "mtp_layers", "multi_token_prediction"):
            if hasattr(target_obj, attr) and getattr(target_obj, attr) is not None:
                # Avoid double-logging when target_obj aliases another
                label = attr if target_name == "root" else f"{target_name}.{attr}"
                if label not in stripped and attr not in stripped:
                    stripped.append(label)
                try:
                    delattr(target_obj, attr)
                except AttributeError:
                    setattr(target_obj, attr, None)

    return backbone, stripped, params_before


def filter_qwen_state_dict(
    state_dict: dict[str, torch.Tensor],
    strip_prefixes: tuple[str, ...] = (
        "lm_head.",
        "visual.",
        "model.visual.",
        "vision_tower.",
        "mtp.",
        "mtp_layers.",
        "model.mtp.",
    ),
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Filter out `lm_head`, `visual`, and `mtp` tensors prior to loading a checkpoint."""
    kept: dict[str, torch.Tensor] = {}
    removed_keys: list[str] = []
    for key, tensor in state_dict.items():
        if key.startswith(strip_prefixes):
            removed_keys.append(key)
        else:
            kept[key] = tensor
    return kept, removed_keys


def save_jev_head(
    head: JevDecisionHead,
    config: JevHeadConfig,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save lightweight `head.safetensors` and `decision_config.json`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "head.safetensors"
    config_path = out / "decision_config.json"

    state = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    save_file(state, str(weights_path))
    config.save_json(config_path)
    return weights_path, config_path


def load_jev_head(
    model_dir: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[JevDecisionHead, JevHeadConfig]:
    """Load `JevDecisionHead` and `JevHeadConfig` from a directory."""
    src = Path(model_dir)
    config = JevHeadConfig.from_json(src / "decision_config.json")
    head = JevDecisionHead(config)
    state = load_file(str(src / "head.safetensors"), device=str(device))
    head.load_state_dict(state, strict=True)
    head.to(device)
    return head, config
