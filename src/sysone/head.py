"""Dynamic, calibrated Jev decision head with zero-shot lm_head probe initialization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sysone.config import DecisionMode, JevHeadConfig


class RMSNorm(nn.Module):
    """Lightweight RMSNorm used inside the Jev residual interaction branch."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


@dataclass
class JevDecisionOutput:
    """Structured output returned by `QwenJevForDecision.decide()`."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    chosen_index: int
    chosen_option: str | None
    confidence: float
    entropy: float
    temperature: float
    mode: DecisionMode
    options: list[str]

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "options": self.options,
            "logits": [float(v) for v in self.logits.detach().cpu().tolist()],
            "probabilities": [float(v) for v in self.probabilities.detach().cpu().tolist()],
            "chosen_index": self.chosen_index,
            "chosen_option": self.chosen_option,
            "confidence": self.confidence,
            "entropy": self.entropy,
            "temperature": self.temperature,
        }


class JevDecisionHead(nn.Module):
    """Dynamic Jev decision head replacing a Qwen `lm_head`.

    Architecture:
      1. Linear zero-shot probe core: `z_base = h_opt @ w_probe + b_probe`.
         When initialized from `lm_head[pos_id] - lm_head[neg_id]`, this reproduces
         the base model's exact zero-shot Yes-vs-No logit difference without any
         training.
      2. Optional zero-initialized residual interaction MLP:
         Combines RMS-normalized `(h_state, h_opt, h_state * h_opt, |h_state - h_opt|)`
         through a SiLU-gated MLP whose final output layer is initialized to zero.
         At step 0, `delta_z == 0`, so the model starts at the exact zero-shot
         baseline and improves monotonically during distillation.
      3. Learnable positive temperature `tau = softplus(raw_temp) + 1e-4` for
         post-hoc or joint probability calibration.
    """

    def __init__(self, config: JevHeadConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_size

        # Optional multi-layer fusion weights (softmax-normalized; initialized to favor final layer
        # so step-0 preserves exact zero-shot equivalence with `lm_head[Yes] - lm_head[No]`)
        self.num_fusion_layers = max(int(config.num_fusion_layers), 1)
        if self.num_fusion_layers > 1:
            init_logits = torch.full((self.num_fusion_layers,), -6.0, dtype=torch.float32)
            init_logits[-1] = 6.0
            self.layer_fusion_logits = nn.Parameter(init_logits)
        else:
            self.layer_fusion_logits = None

        # Linear zero-shot core (1 x hidden_size)
        self.probe = nn.Linear(d, 1, bias=True)
        nn.init.zeros_(self.probe.bias)

        # Optional attention pooling over option tokens
        if config.pooling == "attention":
            self.pool_attn = nn.Linear(d, 1, bias=False)
        else:
            self.pool_attn = None

        # Optional zero-initialized residual interaction MLP
        self.use_residual_mlp = config.use_residual_mlp
        if self.use_residual_mlp:
            self.state_norm = RMSNorm(d)
            self.option_norm = RMSNorm(d)
            self.interaction_in = nn.Linear(d * 4, config.head_dim)
            self.interaction_gate = nn.Linear(d * 4, config.head_dim)
            self.dropout = nn.Dropout(config.dropout)
            self.interaction_out = nn.Linear(config.head_dim, 1, bias=True)
            # Zero-init final projection so step-0 behavior == exact zero-shot probe
            nn.init.zeros_(self.interaction_out.weight)
            nn.init.zeros_(self.interaction_out.bias)
        else:
            self.state_norm = None
            self.option_norm = None
            self.interaction_in = None
            self.interaction_gate = None
            self.dropout = None
            self.interaction_out = None

        # Positive per-primitive temperatures via inverse-softplus parameterization
        init_t = max(float(config.init_temperature), 1e-3)
        raw_t = math.log(math.expm1(init_t)) if init_t < 20.0 else init_t
        self.raw_temperature = nn.Parameter(torch.tensor(raw_t, dtype=torch.float32))
        self.raw_temperature_score = nn.Parameter(torch.tensor(raw_t, dtype=torch.float32))
        self.raw_temperature_noul = nn.Parameter(torch.tensor(raw_t, dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_temperature) + 1e-4

    def get_temperature(self, mode: DecisionMode = "choice") -> torch.Tensor:
        if mode == "score":
            return F.softplus(self.raw_temperature_score) + 1e-4
        if mode in ("noul", "proposition"):
            return F.softplus(self.raw_temperature_noul) + 1e-4
        return self.temperature

    def set_temperature(self, value: float, mode: DecisionMode = "choice") -> None:
        val = max(float(value) - 1e-4, 1e-4)
        raw_t = math.log(math.expm1(val)) if val < 20.0 else val
        with torch.no_grad():
            if mode == "score":
                self.raw_temperature_score.fill_(raw_t)
            elif mode in ("noul", "proposition"):
                self.raw_temperature_noul.fill_(raw_t)
            else:
                self.raw_temperature.fill_(raw_t)

    @torch.no_grad()
    def init_from_probe_vector(
        self,
        weight_diff: torch.Tensor,
        bias_diff: torch.Tensor | float = 0.0,
    ) -> None:
        """Initialize the linear core from `lm_head[pos] - lm_head[neg]`."""
        if weight_diff.ndim == 1:
            weight_diff = weight_diff.unsqueeze(0)
        if weight_diff.shape != self.probe.weight.shape:
            raise ValueError(
                f"Expected probe weight shape {tuple(self.probe.weight.shape)}, "
                f"got {tuple(weight_diff.shape)}"
            )
        self.probe.weight.copy_(weight_diff.to(dtype=self.probe.weight.dtype, device=self.probe.weight.device))
        bias_tensor = torch.as_tensor(bias_diff, dtype=self.probe.bias.dtype, device=self.probe.bias.device)
        self.probe.bias.copy_(bias_tensor.reshape(1))

    def fuse_hidden_layers(self, hidden_layers: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
        """Fuse the last `num_fusion_layers` transformer hidden states with learned softmax weights."""
        if self.layer_fusion_logits is None or len(hidden_layers) == 1:
            return hidden_layers[-1]
        selected = hidden_layers[-self.num_fusion_layers :]
        weights = torch.softmax(self.layer_fusion_logits, dim=0)
        stacked = torch.stack([h.to(dtype=weights.dtype) for h in selected], dim=0)  # [L, ...]
        view_shape = [len(selected)] + [1] * (stacked.ndim - 1)
        return (stacked * weights.view(*view_shape)).sum(dim=0)

    def pool_option_states(
        self,
        option_hidden: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool per-token option hidden states `[K, T, D]` into `[K, D]`.

        Args:
            option_hidden: Tensor of shape `[K, T, D]`.
            option_mask: Boolean or 0/1 mask of shape `[K, T]` (1 for valid tokens).
        """
        mask_bool = option_mask.bool()
        if self.pool_attn is not None:
            scores = self.pool_attn(option_hidden).squeeze(-1)  # [K, T]
            scores = scores.masked_fill(~mask_bool, -1e9)
            weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [K, T, 1]
            return (option_hidden * weights).sum(dim=1)

        # Default: last non-padding token per option
        lengths = mask_bool.long().sum(dim=1).clamp(min=1) - 1  # [K]
        batch_idx = torch.arange(option_hidden.size(0), device=option_hidden.device)
        return option_hidden[batch_idx, lengths]

    def forward(
        self,
        state_hidden: torch.Tensor,
        option_hidden: torch.Tensor,
        option_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute unscaled decision logits `[K]` for K candidate options.

        Args:
            state_hidden: `[D]` or `[1, D]` or `[K, D]` summary vector of the shared state.
            option_hidden: `[K, D]` pooled option vectors, or `[K, T, D]` token sequences.
            option_mask: Optional `[K, T]` mask when `option_hidden` is 3D.
        """
        if option_hidden.ndim == 3:
            if option_mask is None:
                option_mask = torch.ones(
                    option_hidden.shape[:2],
                    dtype=torch.bool,
                    device=option_hidden.device,
                )
            h_opt = self.pool_option_states(option_hidden, option_mask)
        elif option_hidden.ndim == 2:
            h_opt = option_hidden
        else:
            raise ValueError(f"option_hidden must be 2D or 3D, got shape {tuple(option_hidden.shape)}")

        num_options = h_opt.size(0)
        if state_hidden.ndim == 1:
            h_state = state_hidden.unsqueeze(0).expand(num_options, -1)
        elif state_hidden.ndim == 2 and state_hidden.size(0) == 1:
            h_state = state_hidden.expand(num_options, -1)
        elif state_hidden.ndim == 2 and state_hidden.size(0) == num_options:
            h_state = state_hidden
        else:
            raise ValueError(
                f"state_hidden shape {tuple(state_hidden.shape)} incompatible with {num_options} options"
            )

        # Match head parameter dtype (e.g. float32 head over bf16/fp16 backbone)
        head_dtype = self.probe.weight.dtype
        h_opt = h_opt.to(dtype=head_dtype)
        h_state = h_state.to(dtype=head_dtype)

        logits = self.probe(h_opt).squeeze(-1)  # [K]

        if self.use_residual_mlp:
            s_norm = self.state_norm(h_state)
            o_norm = self.option_norm(h_opt)
            features = torch.cat(
                [s_norm, o_norm, s_norm * o_norm, (s_norm - o_norm).abs()],
                dim=-1,
            )
            gated = F.silu(self.interaction_gate(features)) * self.interaction_in(features)
            delta = self.interaction_out(self.dropout(gated)).squeeze(-1)
            logits = logits + delta

        return logits

    def score_probabilities(
        self,
        logits: torch.Tensor,
        mode: DecisionMode = "choice",
    ) -> torch.Tensor:
        """Apply calibrated per-primitive temperature scaling and return probabilities."""
        temp = self.get_temperature(mode).to(dtype=logits.dtype, device=logits.device)
        scaled = logits / temp
        if mode in ("choice", "score"):
            return torch.softmax(scaled, dim=-1)
        if mode in ("noul", "proposition"):
            return torch.sigmoid(scaled)
        raise ValueError(f"Unsupported decision mode: {mode!r}")
