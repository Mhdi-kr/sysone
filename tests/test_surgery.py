"""Tests for Qwen4/Qwen3 surgery, zero-shot equivalence, and safetensors persistence."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from sysone.distill import DecisionExample
from sysone.eval import verify_surgical_equivalence
from sysone.modeling import QwenJevForDecision
from sysone.surgery import filter_qwen_state_dict, load_jev_head


def test_qwen4_multimodal_surgery_strips_visual_lm_head_and_mtp(tiny_qwen4_multimodal, tokenizer) -> None:
    orig_copy = copy.deepcopy(tiny_qwen4_multimodal)
    orig_embed = orig_copy.model.language_model.embed_tokens.weight.detach().clone()

    jev_model = QwenJevForDecision.from_model(
        tiny_qwen4_multimodal,
        tokenizer=tokenizer,
        zero_shot_init=True,
    )
    report = jev_model.surgery_report
    assert report is not None
    assert report.embed_tokens_preserved is True
    assert report.zero_shot_initialized is True
    assert report.params_after_backbone < report.params_before
    assert "model.visual" in report.stripped_modules
    assert any("lm_head" in m for m in report.stripped_modules)
    assert any("mtp" in m for m in report.stripped_modules)

    # Embeddings must remain bit-for-bit identical after surgery
    assert torch.equal(jev_model.backbone.embed_tokens.weight.detach(), orig_embed)

    # Zero-shot surgical equivalence: JevDecisionHead logits == original lm_head[Yes] - lm_head[No]
    ex = DecisionExample(
        state="Customer asks to reset their password.",
        options=["route_to_auth", "route_to_billing", "route_to_sales"],
    )
    eq = verify_surgical_equivalence(
        original_model=orig_copy,
        jev_model=jev_model,
        example=ex,
        tokenizer=tokenizer,
        positive_token_id=report.positive_token_id,
        negative_token_id=report.negative_token_id,
    )
    assert eq["passed"] is True, f"Surgical equivalence failed: {eq}"
    assert eq["max_abs_diff"] < 1e-4


def test_small_qwen3_tied_embeddings_survive_surgery(tiny_qwen3_student, tokenizer) -> None:
    orig_copy = copy.deepcopy(tiny_qwen3_student)
    orig_embed = orig_copy.model.embed_tokens.weight.detach().clone()

    jev_student = QwenJevForDecision.from_model(
        tiny_qwen3_student,
        tokenizer=tokenizer,
        zero_shot_init=True,
    )
    assert jev_student.backbone.config.tie_word_embeddings is False
    assert torch.equal(jev_student.backbone.embed_tokens.weight.detach(), orig_embed)

    ex = DecisionExample(
        state="Which tool retrieves weather forecasts?",
        options=["weather_api", "calculator_api"],
    )
    eq = verify_surgical_equivalence(
        original_model=orig_copy,
        jev_model=jev_student,
        example=ex,
        tokenizer=tokenizer,
        positive_token_id=jev_student.surgery_report.positive_token_id,
        negative_token_id=jev_student.surgery_report.negative_token_id,
    )
    assert eq["passed"] is True


def test_filter_qwen_state_dict() -> None:
    sd = {
        "model.embed_tokens.weight": torch.zeros(4, 4),
        "lm_head.weight": torch.zeros(4, 4),
        "model.visual.patch_embed.weight": torch.zeros(4, 4),
        "mtp.layer.weight": torch.zeros(4, 4),
    }
    kept, removed = filter_qwen_state_dict(sd)
    assert list(kept.keys()) == ["model.embed_tokens.weight"]
    assert set(removed) == {"lm_head.weight", "model.visual.patch_embed.weight", "mtp.layer.weight"}


def test_head_safetensors_roundtrip(tmp_path: Path, tiny_qwen3_student, tokenizer) -> None:
    jev_student = QwenJevForDecision.from_model(
        tiny_qwen3_student,
        tokenizer=tokenizer,
        zero_shot_init=True,
    )
    jev_student.jev_head.set_temperature(1.75)

    saved = jev_student.save_pretrained(tmp_path / "exported_head", head_only=True)
    assert saved["head_weights"].exists()
    assert saved["decision_config"].exists()

    loaded_head, loaded_cfg = load_jev_head(tmp_path / "exported_head")
    assert loaded_cfg.hidden_size == jev_student.head_config.hidden_size
    assert abs(float(loaded_head.temperature.item()) - 1.75) < 1e-3

    for k, v in jev_student.jev_head.state_dict().items():
        assert torch.allclose(v, loaded_head.state_dict()[k])
