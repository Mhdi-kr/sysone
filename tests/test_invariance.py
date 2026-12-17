"""Tests for exact choice-order invariance on Qwen4 (DeltaNet+QSA) and Qwen3."""

from __future__ import annotations

import itertools

import torch

from sysone.modeling import QwenJevForDecision


def test_qwen4_deltanet_prefix_cache_choice_order_invariance(tiny_qwen4_causal, tokenizer) -> None:
    """Verify Qwen4 hybrid Gated DeltaNet + QSA is strictly invariant to option ordering."""
    jev_qwen4 = QwenJevForDecision.from_model(
        tiny_qwen4_causal,
        tokenizer=tokenizer,
        zero_shot_init=True,
    )
    state = "User wants to cancel subscription and request a refund."
    options = ["billing_refund", "technical_support", "account_security"]

    base_out = jev_qwen4.decide(state, options, tokenizer=tokenizer, mode="choice", scoring_mode="prefix_cache")
    assert abs(float(base_out.probabilities.sum().item()) - 1.0) < 1e-5

    for perm in itertools.permutations(range(len(options))):
        perm_opts = [options[i] for i in perm]
        perm_out = jev_qwen4.decide(
            state, perm_opts, tokenizer=tokenizer, mode="choice", scoring_mode="prefix_cache"
        )
        # Reorder permuted logits/probs back to base order
        restored_logits = torch.zeros_like(base_out.logits)
        restored_probs = torch.zeros_like(base_out.probabilities)
        for new_idx, orig_idx in enumerate(perm):
            restored_logits[orig_idx] = perm_out.logits[new_idx]
            restored_probs[orig_idx] = perm_out.probabilities[new_idx]

        assert torch.allclose(base_out.logits, restored_logits, atol=1e-5), (
            f"Logit drift under permutation {perm}: {base_out.logits} vs {restored_logits}"
        )
        assert torch.allclose(base_out.probabilities, restored_probs, atol=1e-5)
        assert perm_out.chosen_option == base_out.chosen_option


def test_qwen3_masked_pack_and_prefix_cache_match(tiny_qwen3_student, tokenizer) -> None:
    """On dense attention backbones, `prefix_cache` and `masked_pack` should agree closely."""
    jev_qwen3 = QwenJevForDecision.from_model(
        tiny_qwen3_student,
        tokenizer=tokenizer,
        zero_shot_init=True,
    )
    state = "Classify the intent of the user query."
    options = ["search_docs", "run_sql", "send_email"]

    out_cache = jev_qwen3.decide(state, options, tokenizer=tokenizer, scoring_mode="prefix_cache")
    out_pack = jev_qwen3.decide(state, options, tokenizer=tokenizer, scoring_mode="masked_pack")

    assert torch.allclose(out_cache.logits, out_pack.logits, atol=1e-4)
    assert torch.allclose(out_cache.probabilities, out_pack.probabilities, atol=1e-4)


def test_proposition_mode_independent_sigmoid(tiny_qwen3_student, tokenizer) -> None:
    jev_qwen3 = QwenJevForDecision.from_model(
        tiny_qwen3_student,
        tokenizer=tokenizer,
        zero_shot_init=True,
    )
    out = jev_qwen3.decide(
        state="The message contains a credit card number and an email address.",
        options=["contains_pii", "contains_profanity"],
        tokenizer=tokenizer,
        mode="proposition",
    )
    assert out.mode == "proposition"
    assert torch.all((out.probabilities >= 0.0) & (out.probabilities <= 1.0))
