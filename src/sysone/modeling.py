"""QwenJevForDecision: Unified Jev decision wrapper for Qwen4 and small Qwen backbones."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sysone.config import DecisionMode, JevHeadConfig
from sysone.head import JevDecisionHead, JevDecisionOutput
from sysone.primitives import (
    ChoiceQuestion,
    ChoiceResult,
    JevPrimitiveResult,
    JevQuestion,
    MultiDecisionResult,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
    parse_question,
    parse_questions_payload,
)
from sysone.surgery import (
    SurgeryReport,
    count_parameters,
    extract_probe_vector_from_lm_head,
    extract_text_backbone,
    load_jev_head,
    save_jev_head,
)


def _infer_hidden_size(backbone: nn.Module) -> int:
    cfg = getattr(backbone, "config", None)
    if cfg is not None:
        if hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
            return int(cfg.text_config.hidden_size)
    embed = getattr(backbone, "embed_tokens", None)
    if embed is not None and hasattr(embed, "weight"):
        return int(embed.weight.shape[1])
    raise ValueError("Could not infer hidden_size from backbone.")


def _repeat_tensor_container(obj: Any, num_options: int) -> Any:
    """Recursively repeat batch-dim-0 tensors of batch size 1 inside dicts/lists/tuples."""
    if isinstance(obj, torch.Tensor):
        if obj.ndim >= 1 and obj.size(0) == 1:
            return obj.repeat_interleave(num_options, dim=0)
        return obj
    if isinstance(obj, dict):
        for k in list(obj.keys()):
            obj[k] = _repeat_tensor_container(obj[k], num_options)
        return obj
    if isinstance(obj, list):
        return [_repeat_tensor_container(v, num_options) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_repeat_tensor_container(v, num_options) for v in obj)
    return obj


def _repeat_cache_for_options(cache: Any, num_options: int) -> Any:
    """Clone and batch-repeat a Transformers cache (`DynamicCache` or legacy tuple).

    Works across both Qwen4 hybrid caches (`LinearAttentionLayer` + `DynamicCompressedLayer`)
    and standard dense KV caches (`DynamicLayer`).
    """
    if cache is None:
        return None
    if num_options == 1:
        return copy.deepcopy(cache)

    cloned = copy.deepcopy(cache)
    if hasattr(cloned, "layers"):
        for layer in cloned.layers:
            if hasattr(layer, "batch_repeat_interleave"):
                layer.batch_repeat_interleave(num_options)
            else:
                # Manual per-layer repeat for Qwen4 LinearAttentionLayer / custom layers
                for attr in ("keys", "values"):
                    val = getattr(layer, attr, None)
                    if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.size(0) == 1:
                        setattr(layer, attr, val.repeat_interleave(num_options, dim=0))
            # Ensure dict-held states in Qwen4 LinearAttentionLayer & DynamicCompressedLayer
            # are also expanded to match `num_options`.
            for attr in (
                "conv_states",
                "recurrent_states",
                "compressed_states",
                "compression_tails",
                "compression_history",
            ):
                mapping = getattr(layer, attr, None)
                if isinstance(mapping, dict):
                    _repeat_tensor_container(mapping, num_options)
        return cloned

    if hasattr(cloned, "batch_repeat_interleave"):
        cloned.batch_repeat_interleave(num_options)
        return cloned

    if isinstance(cloned, tuple):
        return tuple(
            tuple(t.repeat_interleave(num_options, dim=0) for t in layer_kv)
            for layer_kv in cloned
        )
    return cloned


def _backbone_has_trainable_params(backbone: nn.Module) -> bool:
    return any(p.requires_grad for p in backbone.parameters())


def _build_option_isolated_4d_mask(
    state_len: int,
    option_lengths: list[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build a `[1, 1, total_len, total_len]` additive 4D mask isolating options from each other.

    - State tokens attend causally to state tokens.
    - Each option i attends to all state tokens and causally to its own tokens,
      never to any other option j != i.
    """
    total_len = state_len + sum(option_lengths)
    neg_inf = torch.finfo(dtype).min
    allowed = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)

    # State causal triangle
    state_idx = torch.arange(state_len, device=device)
    allowed[:state_len, :state_len] = state_idx.unsqueeze(1) >= state_idx.unsqueeze(0)

    offset = state_len
    for opt_len in option_lengths:
        end = offset + opt_len
        # Attend to full state
        allowed[offset:end, :state_len] = True
        # Causal within own option span
        opt_idx = torch.arange(opt_len, device=device)
        allowed[offset:end, offset:end] = opt_idx.unsqueeze(1) >= opt_idx.unsqueeze(0)
        offset = end

    mask = torch.full((total_len, total_len), neg_inf, dtype=dtype, device=device)
    mask.masked_fill_(allowed, 0.0)
    return mask.unsqueeze(0).unsqueeze(0)


class QwenJevForDecision(nn.Module):
    """Text-only Qwen4 or Small-Qwen backbone paired with a dynamic `JevDecisionHead`.

    Supports:
      - `prefix_cache` (default, DeltaNet-safe): prefills shared `state` once,
        branches prefix cache across all K candidate options in parallel.
      - `masked_pack`: packed 4D attention mask + shared `position_ids` for dense backbones.
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: JevDecisionHead,
        head_config: JevHeadConfig,
        surgery_report: SurgeryReport | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.jev_head = head
        self.head_config = head_config
        self.surgery_report = surgery_report

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        tokenizer: Any | None = None,
        head_config: JevHeadConfig | None = None,
        zero_shot_init: bool = True,
        positive_token_id: int | None = None,
        negative_token_id: int | None = None,
        base_model_name_or_path: str | None = None,
    ) -> QwenJevForDecision:
        """Perform in-memory surgery on an already-loaded Qwen4 or small Qwen model."""
        model_class = type(model).__name__

        probe_weight: torch.Tensor | None = None
        probe_bias = 0.0
        pos_id: int | None = positive_token_id
        neg_id: int | None = negative_token_id

        pos_tok = head_config.positive_token if head_config is not None else "Yes"
        neg_tok = head_config.negative_token if head_config is not None else "No"

        if zero_shot_init:
            probe_weight, probe_bias, pos_id, neg_id = extract_probe_vector_from_lm_head(
                model=model,
                tokenizer=tokenizer,
                positive_token=pos_tok,
                negative_token=neg_tok,
                positive_token_id=positive_token_id,
                negative_token_id=negative_token_id,
            )

        backbone, stripped, params_before = extract_text_backbone(model)
        hidden_size = _infer_hidden_size(backbone)

        if head_config is None:
            head_config = JevHeadConfig(
                hidden_size=hidden_size,
                base_model_name_or_path=base_model_name_or_path,
                stripped_modules=tuple(stripped),
            )
        else:
            head_config.hidden_size = hidden_size
            head_config.stripped_modules = tuple(stripped)
            if base_model_name_or_path is not None:
                head_config.base_model_name_or_path = base_model_name_or_path

        head = JevDecisionHead(head_config)
        if zero_shot_init and probe_weight is not None:
            head.init_from_probe_vector(probe_weight, probe_bias)

        # Place head on same device as backbone (keep head in float32 for calibration precision)
        first_param = next(backbone.parameters(), None)
        if first_param is not None:
            head.to(device=first_param.device, dtype=torch.float32)

        params_backbone = count_parameters(backbone)
        params_head = count_parameters(head)
        params_total = params_backbone + params_head
        params_removed = max(params_before - params_total, 0)
        reduction_pct = (params_removed / params_before * 100.0) if params_before > 0 else 0.0

        embed = getattr(backbone, "embed_tokens", None)
        report = SurgeryReport(
            model_class=model_class,
            backbone_class=type(backbone).__name__,
            params_before=params_before,
            params_after_backbone=params_backbone,
            params_jev_head=params_head,
            params_after_total=params_total,
            params_removed=params_removed,
            reduction_pct=round(reduction_pct, 4),
            stripped_modules=list(stripped),
            zero_shot_initialized=zero_shot_init and probe_weight is not None,
            positive_token=pos_tok if zero_shot_init else None,
            negative_token=neg_tok if zero_shot_init else None,
            positive_token_id=pos_id,
            negative_token_id=neg_id,
            embed_tokens_preserved=embed is not None and hasattr(embed, "weight"),
        )

        return cls(
            backbone=backbone,
            head=head,
            head_config=head_config,
            surgery_report=report,
        )

    @classmethod
    def from_pretrained_qwen(
        cls,
        model_name_or_path: str | Path,
        tokenizer: Any | None = None,
        head_config: JevHeadConfig | None = None,
        head_dir: str | Path | None = None,
        zero_shot_init: bool = True,
        trust_remote_code: bool = True,
        **from_pretrained_kwargs: Any,
    ) -> QwenJevForDecision:
        """Load a Hugging Face Qwen4 / Qwen3.5 / Qwen3 / Qwen2 checkpoint, perform surgery, and attach Jev."""
        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        if tokenizer is None and zero_shot_init and head_dir is None:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path,
                trust_remote_code=trust_remote_code,
            )

        base_model = None
        last_err: Exception | None = None
        for loader in (AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel):
            try:
                base_model = loader.from_pretrained(
                    model_name_or_path,
                    trust_remote_code=trust_remote_code,
                    **from_pretrained_kwargs,
                )
                break
            except Exception as err:
                last_err = err
        if base_model is None:
            raise RuntimeError(f"Failed to load {model_name_or_path!r}: {last_err}") from last_err
        instance = cls.from_model(
            model=base_model,
            tokenizer=tokenizer,
            head_config=head_config,
            zero_shot_init=zero_shot_init and head_dir is None,
            base_model_name_or_path=str(model_name_or_path),
        )
        if head_dir is not None:
            device = next(instance.backbone.parameters()).device
            loaded_head, loaded_cfg = load_jev_head(head_dir, device=device)
            instance.jev_head = loaded_head
            instance.head_config = loaded_cfg
            lora_dir = Path(head_dir) / "lora_adapter"
            if lora_dir.exists():
                from peft import PeftModel
                instance.backbone = PeftModel.from_pretrained(instance.backbone, str(lora_dir))
                instance.backbone.to(device)
        return instance

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.jev_head.parameters():
            p.requires_grad = True

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    @property
    def device(self) -> torch.device:
        param = next(self.backbone.parameters(), None)
        return param.device if param is not None else torch.device("cpu")

    def _forward_prefix_cache(
        self,
        state_ids: torch.Tensor,
        option_id_lists: list[list[int]],
        pad_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """DeltaNet-safe exact choice-order-invariant scoring.

        Inference / frozen-backbone path:
          Prefills `state_ids` ONCE, clones & repeats the prefix cache across K options,
          and evaluates all K options in a single parallel batch starting at `pos = state_len`.

        Trainable-backbone path (LoRA / full fine-tune):
          Runs differentiable batched `[state_ids + opt_i_ids]` so autograd flows cleanly
          through both state and option tokens with mathematically identical results.
        """
        device = self.device
        num_options = len(option_id_lists)
        state_len = state_ids.size(1)
        max_opt_len = max(len(ids) for ids in option_id_lists)

        opt_ids = torch.full((num_options, max_opt_len), pad_token_id, dtype=torch.long, device=device)
        opt_mask = torch.zeros((num_options, max_opt_len), dtype=torch.long, device=device)
        for i, ids in enumerate(option_id_lists):
            opt_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            opt_mask[i, : len(ids)] = 1

        need_backbone_grad = torch.is_grad_enabled() and _backbone_has_trainable_params(self.backbone)
        use_fusion = self.head_config.num_fusion_layers > 1

        if need_backbone_grad:
            # Differentiable batched path: identical per-option context & positions
            state_batch = state_ids.expand(num_options, -1)
            full_ids = torch.cat([state_batch, opt_ids], dim=1)
            state_mask = torch.ones((num_options, state_len), dtype=torch.long, device=device)
            full_mask = torch.cat([state_mask, opt_mask], dim=1)
            pos_ids = torch.arange(state_len + max_opt_len, dtype=torch.long, device=device).unsqueeze(0).expand(
                num_options, -1
            )
            out = self.backbone(
                input_ids=full_ids,
                attention_mask=full_mask,
                position_ids=pos_ids,
                use_cache=False,
                output_hidden_states=use_fusion,
            )
            hidden = (
                self.jev_head.fuse_hidden_layers(out.hidden_states)
                if (use_fusion and getattr(out, "hidden_states", None) is not None)
                else out.last_hidden_state
            )
            state_hidden = hidden[:, state_len - 1, :]  # [K, D]
            option_hidden = hidden[:, state_len:, :]  # [K, T_opt, D]
            return state_hidden, option_hidden, opt_mask

        # Fast single-prefill prefix-cache path (no backbone gradients needed)
        with torch.no_grad():
            state_mask = torch.ones((1, state_len), dtype=torch.long, device=device)
            state_pos = torch.arange(state_len, dtype=torch.long, device=device).unsqueeze(0)
            prefix_out = self.backbone(
                input_ids=state_ids,
                attention_mask=state_mask,
                position_ids=state_pos,
                use_cache=True,
                output_hidden_states=use_fusion,
            )
            prefix_h = (
                self.jev_head.fuse_hidden_layers(prefix_out.hidden_states)
                if (use_fusion and getattr(prefix_out, "hidden_states", None) is not None)
                else prefix_out.last_hidden_state
            )
            state_hidden = prefix_h[0, -1, :]  # [D]
            prefix_cache = _repeat_cache_for_options(prefix_out.past_key_values, num_options)

            # All K options start at exact position `state_len`
            opt_pos = (
                torch.arange(state_len, state_len + max_opt_len, dtype=torch.long, device=device)
                .unsqueeze(0)
                .expand(num_options, -1)
            )
            full_attn_mask = torch.cat(
                [torch.ones((num_options, state_len), dtype=torch.long, device=device), opt_mask],
                dim=1,
            )
            opt_kwargs: dict[str, Any] = {
                "input_ids": opt_ids,
                "attention_mask": full_attn_mask,
                "position_ids": opt_pos,
                "use_cache": False,
                "output_hidden_states": use_fusion,
            }
            import inspect
            fwd_params = inspect.signature(self.backbone.forward).parameters
            if "cache" in fwd_params:
                opt_kwargs["cache"] = prefix_cache
            else:
                opt_kwargs["past_key_values"] = prefix_cache
            opt_out = self.backbone(**opt_kwargs)
            option_hidden = (
                self.jev_head.fuse_hidden_layers(opt_out.hidden_states)
                if (use_fusion and getattr(opt_out, "hidden_states", None) is not None)
                else opt_out.last_hidden_state
            )  # [K, T_opt, D]

        return state_hidden, option_hidden, opt_mask

    def _forward_masked_pack(
        self,
        state_ids: torch.Tensor,
        option_id_lists: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packed single-sequence 4D-masked scoring (for pure attention backbones)."""
        device = self.device
        state_len = state_ids.size(1)
        option_lengths = [len(ids) for ids in option_id_lists]
        num_options = len(option_id_lists)
        max_opt_len = max(option_lengths)

        flat_opt = [tok for ids in option_id_lists for tok in ids]
        packed_ids = torch.cat(
            [state_ids[0], torch.tensor(flat_opt, dtype=torch.long, device=device)],
            dim=0,
        ).unsqueeze(0)

        # Shared position IDs: every option starts at `state_len`
        pos_parts = [torch.arange(state_len, dtype=torch.long, device=device)]
        for opt_len in option_lengths:
            pos_parts.append(torch.arange(state_len, state_len + opt_len, dtype=torch.long, device=device))
        packed_pos = torch.cat(pos_parts, dim=0).unsqueeze(0)

        backbone_dtype = next(self.backbone.parameters()).dtype
        mask_4d = _build_option_isolated_4d_mask(state_len, option_lengths, dtype=backbone_dtype, device=device)

        need_backbone_grad = torch.is_grad_enabled() and _backbone_has_trainable_params(self.backbone)
        ctx = torch.enable_grad() if need_backbone_grad else torch.no_grad()
        with ctx:
            out = self.backbone(
                input_ids=packed_ids,
                attention_mask=mask_4d,
                position_ids=packed_pos,
                use_cache=False,
            )
            hidden = out.last_hidden_state[0]  # [total_len, D]

        state_hidden = hidden[state_len - 1]  # [D]
        hidden_dim = hidden.size(-1)
        option_hidden = torch.zeros((num_options, max_opt_len, hidden_dim), dtype=hidden.dtype, device=device)
        option_mask = torch.zeros((num_options, max_opt_len), dtype=torch.long, device=device)

        offset = state_len
        for i, opt_len in enumerate(option_lengths):
            option_hidden[i, :opt_len] = hidden[offset : offset + opt_len]
            option_mask[i, :opt_len] = 1
            offset += opt_len

        return state_hidden, option_hidden, option_mask

    def forward_decision(
        self,
        state_ids: list[int] | torch.Tensor,
        option_id_lists: list[list[int]],
        pad_token_id: int = 0,
        scoring_mode: str | None = None,
    ) -> torch.Tensor:
        """Return unscaled Jev decision logits `[K]` for K tokenized candidate options."""
        if not option_id_lists:
            raise ValueError("option_id_lists must contain at least one option.")
        if any(len(ids) == 0 for ids in option_id_lists):
            raise ValueError("Every option must contain at least one token.")

        device = self.device
        if isinstance(state_ids, torch.Tensor):
            state_tensor = state_ids.to(device=device, dtype=torch.long)
            if state_tensor.ndim == 1:
                state_tensor = state_tensor.unsqueeze(0)
        else:
            state_tensor = torch.tensor([state_ids], dtype=torch.long, device=device)

        mode = scoring_mode or self.head_config.scoring_mode
        if mode == "prefix_cache":
            state_h, opt_h, opt_mask = self._forward_prefix_cache(state_tensor, option_id_lists, pad_token_id)
        elif mode == "masked_pack":
            state_h, opt_h, opt_mask = self._forward_masked_pack(state_tensor, option_id_lists)
        else:
            raise ValueError(f"Unsupported scoring_mode: {mode!r}")

        return self.jev_head(state_h, opt_h, opt_mask)

    def encode_decision_inputs(
        self,
        state: str,
        options: list[str],
        tokenizer: Any,
    ) -> tuple[list[int], list[list[int]], int]:
        """Tokenize state and options with consistent probe suffix formatting."""
        state_text = f"{state.rstrip()}\nOption: "
        suffix = self.head_config.probe_suffix

        if hasattr(tokenizer, "encode"):
            state_ids = tokenizer.encode(state_text, add_special_tokens=True)
            option_id_lists = [
                tokenizer.encode(f"{opt}{suffix}", add_special_tokens=False) for opt in options
            ]
        else:
            state_ids = tokenizer(state_text, add_special_tokens=True)["input_ids"]
            option_id_lists = [
                tokenizer(f"{opt}{suffix}", add_special_tokens=False)["input_ids"] for opt in options
            ]

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
        return list(state_ids), [list(x) for x in option_id_lists], int(pad_id)

    @torch.no_grad()
    def decide(
        self,
        state: str,
        options: list[str],
        tokenizer: Any,
        mode: DecisionMode = "choice",
        scoring_mode: str | None = None,
    ) -> JevDecisionOutput:
        """High-level single-pass decision API returning calibrated probabilities."""
        self.eval()
        state_ids, option_id_lists, pad_id = self.encode_decision_inputs(state, options, tokenizer)
        logits = self.forward_decision(
            state_ids=state_ids,
            option_id_lists=option_id_lists,
            pad_token_id=pad_id,
            scoring_mode=scoring_mode,
        )
        probs = self.jev_head.score_probabilities(logits, mode=mode)

        if mode in ("choice", "score"):
            chosen_idx = int(torch.argmax(probs).item())
            chosen_opt = options[chosen_idx]
            confidence = float(probs[chosen_idx].item())
            p_clamped = probs.clamp(min=1e-12)
            entropy = float((-(p_clamped * p_clamped.log()).sum()).item())
        else:
            chosen_idx = int(torch.argmax(probs).item())
            chosen_opt = options[chosen_idx]
            confidence = float(probs[chosen_idx].item())
            p_c = probs.clamp(min=1e-12, max=1.0 - 1e-12)
            entropy = float((-(p_c * p_c.log() + (1.0 - p_c) * (1.0 - p_c).log()).mean()).item())

        return JevDecisionOutput(
            logits=logits.detach().cpu(),
            probabilities=probs.detach().cpu(),
            chosen_index=chosen_idx,
            chosen_option=chosen_opt,
            confidence=confidence,
            entropy=entropy,
            temperature=float(self.jev_head.get_temperature(mode).item()),
            mode=mode,
            options=list(options),
        )

    def _encode_text(self, text: str, tokenizer: Any, add_special_tokens: bool) -> list[int]:
        if hasattr(tokenizer, "encode"):
            return list(tokenizer.encode(text, add_special_tokens=add_special_tokens))
        return list(tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"])

    def _get_pad_id(self, tokenizer: Any) -> int:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
        return int(pad_id)

    def _format_question_branches(self, question: JevQuestion) -> tuple[list[str], list[str], list[float] | None]:
        """Return `(branch_texts, labels, optional_numeric_values)` for any Jev primitive."""
        choice_suffix = self.head_config.probe_suffix
        score_suffix = self.head_config.score_suffix
        noul_suffix = self.head_config.noul_suffix

        if isinstance(question, ChoiceQuestion):
            pairs = question.normalized_criteria()
            labels = [lbl for lbl, _ in pairs]
            branches = [
                f"\nQuestion: {question.instructions}\nOption ({lbl}): {desc}{choice_suffix}"
                if desc != lbl
                else f"\nQuestion: {question.instructions}\nOption: {lbl}{choice_suffix}"
                for lbl, desc in pairs
            ]
            return branches, labels, None

        if isinstance(question, ScoreQuestion):
            triples = question.normalized_criteria()
            labels = [lbl for lbl, _, _ in triples]
            values = [val for _, _, val in triples]
            branches = [
                f"\nQuestion: {question.instructions}\nRating ({lbl}): {desc}{score_suffix}"
                if desc != lbl
                else f"\nQuestion: {question.instructions}\nRating: {lbl}{score_suffix}"
                for lbl, desc, _ in triples
            ]
            return branches, labels, values

        if isinstance(question, NoulQuestion):
            branch = f"\nQuestion: {question.instructions}{noul_suffix}"
            return [branch], ["noul"], None

        raise ValueError(f"Unsupported question type: {type(question)!r}")

    def _decode_question_result(
        self,
        question: JevQuestion,
        branch_logits: torch.Tensor,
        labels: list[str],
        values: list[float] | None,
    ) -> JevPrimitiveResult:
        if isinstance(question, ChoiceQuestion):
            probs = self.jev_head.score_probabilities(branch_logits, mode="choice")
            chosen_idx = int(torch.argmax(probs).item())
            p_clamped = probs.clamp(min=1e-12)
            entropy = float((-(p_clamped * p_clamped.log()).sum()).item())
            return ChoiceResult(
                type="choice",
                choice=labels[chosen_idx],
                chosen_index=chosen_idx,
                probabilities={lbl: float(p) for lbl, p in zip(labels, probs.tolist())},
                logits={lbl: float(lg) for lbl, lg in zip(labels, branch_logits.tolist())},
                confidence=float(probs[chosen_idx].item()),
                entropy=entropy,
                temperature=float(self.jev_head.get_temperature("choice").item()),
            )

        if isinstance(question, ScoreQuestion):
            assert values is not None
            probs = self.jev_head.score_probabilities(branch_logits, mode="score")
            selected_idx = int(torch.argmax(probs).item())
            val_tensor = torch.tensor(values, dtype=probs.dtype, device=probs.device)
            expected_score = float((probs * val_tensor).sum().item())
            p_clamped = probs.clamp(min=1e-12)
            entropy = float((-(p_clamped * p_clamped.log()).sum()).item())
            return ScoreResult(
                type="score",
                score=expected_score,
                selected_level=labels[selected_idx],
                selected_index=selected_idx,
                legend={lbl: float(val) for lbl, val in zip(labels, values)},
                probabilities={lbl: float(p) for lbl, p in zip(labels, probs.tolist())},
                logits={lbl: float(lg) for lbl, lg in zip(labels, branch_logits.tolist())},
                confidence=float(probs[selected_idx].item()),
                entropy=entropy,
                temperature=float(self.jev_head.get_temperature("score").item()),
            )

        if isinstance(question, NoulQuestion):
            probs = self.jev_head.score_probabilities(branch_logits, mode="noul")
            p_yes = float(probs[0].item())
            p_c = min(max(p_yes, 1e-12), 1.0 - 1e-12)
            entropy = float(-(p_c * math.log(p_c) + (1.0 - p_c) * math.log(1.0 - p_c)))
            return NoulResult(
                type="noul",
                noul=p_yes,
                value=p_yes >= question.threshold,
                logit=float(branch_logits[0].item()),
                confidence=max(p_yes, 1.0 - p_yes),
                entropy=entropy,
                temperature=float(self.jev_head.get_temperature("noul").item()),
            )

        raise ValueError(f"Unsupported question type: {type(question)!r}")

    @torch.no_grad()
    def decide_questions(
        self,
        state: str,
        questions: dict[str, dict[str, Any] | JevQuestion],
        tokenizer: Any,
        scoring_mode: str | None = None,
    ) -> MultiDecisionResult:
        """Evaluate any bundle of `choice`, `score`, and `noul` questions in ONE state prefill."""
        self.eval()
        parsed = parse_questions_payload(questions)
        if not parsed:
            return MultiDecisionResult(results={}, num_questions=0, num_total_branches=0, prefill_count=0)

        state_ids = self._encode_text(state.rstrip(), tokenizer, add_special_tokens=True)
        pad_id = self._get_pad_id(tokenizer)

        all_branch_ids: list[list[int]] = []
        slices: list[tuple[str, JevQuestion, int, int, list[str], list[float] | None]] = []

        cursor = 0
        for q_name, q_obj in parsed.items():
            branch_texts, labels, values = self._format_question_branches(q_obj)
            branch_ids = [self._encode_text(txt, tokenizer, add_special_tokens=False) for txt in branch_texts]
            start = cursor
            end = cursor + len(branch_ids)
            all_branch_ids.extend(branch_ids)
            slices.append((q_name, q_obj, start, end, labels, values))
            cursor = end

        all_logits = self.forward_decision(
            state_ids=state_ids,
            option_id_lists=all_branch_ids,
            pad_token_id=pad_id,
            scoring_mode=scoring_mode,
        ).detach().cpu()

        results: dict[str, JevPrimitiveResult] = {}
        for q_name, q_obj, start, end, labels, values in slices:
            results[q_name] = self._decode_question_result(
                question=q_obj,
                branch_logits=all_logits[start:end],
                labels=labels,
                values=values,
            )

        return MultiDecisionResult(
            results=results,
            num_questions=len(parsed),
            num_total_branches=len(all_branch_ids),
            prefill_count=1,
        )

    @torch.no_grad()
    def decide_choice(
        self,
        state: str,
        question: ChoiceQuestion | dict[str, Any],
        tokenizer: Any,
        scoring_mode: str | None = None,
    ) -> ChoiceResult:
        q = parse_question(question)
        if not isinstance(q, ChoiceQuestion):
            raise TypeError(f"Expected ChoiceQuestion, got {type(q).__name__}")
        res = self.decide_questions(state, {"q": q}, tokenizer=tokenizer, scoring_mode=scoring_mode)
        out = res.results["q"]
        assert isinstance(out, ChoiceResult)
        return out

    @torch.no_grad()
    def decide_score(
        self,
        state: str,
        question: ScoreQuestion | dict[str, Any],
        tokenizer: Any,
        scoring_mode: str | None = None,
    ) -> ScoreResult:
        q = parse_question(question)
        if not isinstance(q, ScoreQuestion):
            raise TypeError(f"Expected ScoreQuestion, got {type(q).__name__}")
        res = self.decide_questions(state, {"q": q}, tokenizer=tokenizer, scoring_mode=scoring_mode)
        out = res.results["q"]
        assert isinstance(out, ScoreResult)
        return out

    @torch.no_grad()
    def decide_noul(
        self,
        state: str,
        question: NoulQuestion | dict[str, Any],
        tokenizer: Any,
        scoring_mode: str | None = None,
    ) -> NoulResult:
        q = parse_question(question)
        if not isinstance(q, NoulQuestion):
            raise TypeError(f"Expected NoulQuestion, got {type(q).__name__}")
        res = self.decide_questions(state, {"q": q}, tokenizer=tokenizer, scoring_mode=scoring_mode)
        out = res.results["q"]
        assert isinstance(out, NoulResult)
        return out

    def save_pretrained(self, output_dir: str | Path, head_only: bool = True) -> dict[str, Path]:
        """Save lightweight Jev head artifacts (`head.safetensors` + `decision_config.json`)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        weights_path, config_path = save_jev_head(self.jev_head, self.head_config, out)
        saved: dict[str, Path] = {
            "head_weights": weights_path,
            "decision_config": config_path,
        }
        # Automatically save LoRA adapter if backbone is a PEFT model
        if hasattr(self.backbone, "peft_config") and hasattr(self.backbone, "save_pretrained"):
            lora_dir = out / "lora_adapter"
            self.backbone.save_pretrained(lora_dir)
            saved["lora_adapter"] = lora_dir
        if not head_only and hasattr(self.backbone, "save_pretrained"):
            backbone_dir = out / "backbone"
            self.backbone.save_pretrained(backbone_dir)
            saved["backbone"] = backbone_dir
        return saved


# Friendly alias matching the Qwen4-Jev naming convention
Qwen4ForDecision = QwenJevForDecision
