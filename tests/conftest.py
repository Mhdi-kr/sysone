"""Pytest fixtures using native tiny Qwen4 (DeltaNet+QSA) and Qwen3 backbones."""

from __future__ import annotations

import copy
import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen4ForCausalLM, Qwen4TextConfig


class TinyWordTokenizer:
    """Deterministic lightweight tokenizer with fixed Yes/No probe tokens for fast tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self._fixed = {
            "Yes": 3,
            "No": 4,
            "True": 5,
            "False": 6,
        }

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        for token in text.strip().split():
            if token in self._fixed:
                ids.append(self._fixed[token])
            else:
                # Stable deterministic hash into [7, vocab_size - 1]
                h = 7 + (sum(ord(c) * (i + 1) for i, c in enumerate(token)) % (self.vocab_size - 7))
                ids.append(h)
        if not ids:
            ids.append(7)
        return ids


class Qwen4MultimodalStub(nn.Module):
    """Wraps a real native `Qwen4ForCausalLM` with `visual` and `mtp` modules to test full surgery."""

    def __init__(self, qwen4_causal: Qwen4ForCausalLM) -> None:
        super().__init__()
        self.config = qwen4_causal.config
        self.model = nn.Module()
        self.model.language_model = qwen4_causal.model
        self.model.visual = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32))
        self.lm_head = qwen4_causal.lm_head
        self.mtp = nn.Linear(qwen4_causal.config.hidden_size, qwen4_causal.config.hidden_size)

    def forward(self, input_ids: torch.Tensor, **kwargs):
        out = self.model.language_model(input_ids=input_ids, **kwargs)
        logits = self.lm_head(out.last_hidden_state)
        return type("Out", (), {"logits": logits, "last_hidden_state": out.last_hidden_state})()


@pytest.fixture
def tokenizer() -> TinyWordTokenizer:
    return TinyWordTokenizer(vocab_size=128)


@pytest.fixture
def tiny_qwen4_causal() -> Qwen4ForCausalLM:
    """Real native Qwen4ForCausalLM with 3 Gated DeltaNet layers + 1 QSA layer."""
    torch.manual_seed(0)
    cfg = Qwen4TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=2,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_head_dim=8,
        tie_word_embeddings=False,
    )
    return Qwen4ForCausalLM(cfg).eval()


@pytest.fixture
def tiny_qwen4_multimodal(tiny_qwen4_causal: Qwen4ForCausalLM) -> Qwen4MultimodalStub:
    return Qwen4MultimodalStub(copy.deepcopy(tiny_qwen4_causal)).eval()


@pytest.fixture
def tiny_qwen3_student() -> Qwen3ForCausalLM:
    """Real native Qwen3ForCausalLM representing a small dense Qwen student."""
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,  # Intentionally tied to test safe untying during surgery
    )
    return Qwen3ForCausalLM(cfg).eval()
