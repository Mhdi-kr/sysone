"""Post-hoc temperature calibration for Jev decision heads."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from sysone.distill import DecisionExample
from sysone.losses import expected_calibration_error, multiclass_brier, multiclass_nll
from sysone.modeling import QwenJevForDecision


@dataclass
class CalibrationReport:
    """Before/after metrics for post-hoc temperature scaling."""

    num_val_examples: int
    temperature_before: float
    temperature_after: float
    nll_before: float
    nll_after: float
    brier_before: float
    brier_after: float
    ece_before: float
    ece_after: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TemperatureCalibrator:
    """Fits the scalar temperature parameter of `JevDecisionHead` on a validation set."""

    def __init__(self, max_iter: int = 50, lr: float = 0.1) -> None:
        self.max_iter = max_iter
        self.lr = lr

    def fit_logits(
        self,
        logits_list: list[torch.Tensor],
        labels: list[int],
        initial_temperature: float = 1.0,
    ) -> tuple[float, CalibrationReport]:
        """Fit optimal positive temperature directly from precomputed validation logits."""
        if not logits_list or len(logits_list) != len(labels):
            raise ValueError("logits_list and labels must be non-empty and have matching lengths.")

        t_before = max(float(initial_temperature), 1e-4)
        probs_before = [F.softmax(lg.float() / t_before, dim=-1) for lg in logits_list]
        nll_before = multiclass_nll(logits_list, labels, temperature=t_before)
        brier_before = multiclass_brier(probs_before, labels)
        ece_before = expected_calibration_error(probs_before, labels)

        log_temp = torch.nn.Parameter(torch.tensor(float(torch.log(torch.tensor(t_before))), dtype=torch.float32))
        optimizer = torch.optim.LBFGS([log_temp], lr=self.lr, max_iter=self.max_iter)

        cached_logits = [lg.detach().float() for lg in logits_list]

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(min=1e-3, max=100.0)
            loss = torch.tensor(0.0, dtype=torch.float32)
            for lg, lbl in zip(cached_logits, labels):
                loss = loss + F.cross_entropy((lg / temp).unsqueeze(0), torch.tensor([lbl], dtype=torch.long))
            loss = loss / len(cached_logits)
            loss.backward()
            return loss

        optimizer.step(closure)
        t_after = float(torch.exp(log_temp.detach()).clamp(min=1e-3, max=100.0).item())

        probs_after = [F.softmax(lg.float() / t_after, dim=-1) for lg in logits_list]
        nll_after = multiclass_nll(logits_list, labels, temperature=t_after)
        brier_after = multiclass_brier(probs_after, labels)
        ece_after = expected_calibration_error(probs_after, labels)

        report = CalibrationReport(
            num_val_examples=len(labels),
            temperature_before=round(t_before, 4),
            temperature_after=round(t_after, 4),
            nll_before=round(nll_before, 4),
            nll_after=round(nll_after, 4),
            brier_before=round(brier_before, 4),
            brier_after=round(brier_after, 4),
            ece_before=round(ece_before, 4),
            ece_after=round(ece_after, 4),
        )
        return t_after, report

    @torch.no_grad()
    def calibrate_model(
        self,
        model: QwenJevForDecision,
        val_examples: list[DecisionExample],
        tokenizer: Any,
    ) -> CalibrationReport:
        """Collect validation logits from `model`, fit temperature, and update `model.jev_head`."""
        model.eval()
        logits_list: list[torch.Tensor] = []
        labels: list[int] = []
        mode = "choice"
        for ex in val_examples:
            if ex.label is None:
                continue
            mode = ex.mode
            out = model.decide(ex.state, ex.options, tokenizer=tokenizer, mode=ex.mode)
            logits_list.append(out.logits)
            labels.append(ex.label)

        t_before = float(model.jev_head.get_temperature(mode).item())
        if mode in ("noul", "proposition") and logits_list and logits_list[0].numel() == 1:
            # Binary temperature calibration via BCE
            log_temp = torch.nn.Parameter(torch.tensor(float(torch.log(torch.tensor(max(t_before, 1e-4)))), dtype=torch.float32))
            opt = torch.optim.LBFGS([log_temp], lr=self.lr, max_iter=self.max_iter)
            cached = [lg.detach().float() for lg in logits_list]
            targets = [torch.tensor([float(lbl)], dtype=torch.float32) for lbl in labels]

            def bce_at(temp_val: float) -> tuple[float, float]:
                nll_s = 0.0
                brier_s = 0.0
                for lg, tgt in zip(cached, targets):
                    nll_s += float(F.binary_cross_entropy_with_logits(lg / temp_val, tgt).item())
                    p = torch.sigmoid(lg / temp_val)
                    brier_s += float(((p - tgt) ** 2).item())
                return nll_s / len(cached), brier_s / len(cached)

            nll_b, brier_b = bce_at(t_before)
            with torch.enable_grad():
                def closure() -> torch.Tensor:
                    opt.zero_grad()
                    t_c = torch.exp(log_temp).clamp(min=1e-3, max=100.0)
                    loss = sum(F.binary_cross_entropy_with_logits(lg / t_c, tgt) for lg, tgt in zip(cached, targets)) / len(cached)
                    loss.backward()
                    return loss
                opt.step(closure)
            t_after = float(torch.exp(log_temp.detach()).clamp(min=1e-3, max=100.0).item())
            nll_a, brier_a = bce_at(t_after)
            model.jev_head.set_temperature(t_after, mode=mode)
            return CalibrationReport(
                num_val_examples=len(labels),
                temperature_before=round(t_before, 4),
                temperature_after=round(t_after, 4),
                nll_before=round(nll_b, 4),
                nll_after=round(nll_a, 4),
                brier_before=round(brier_b, 4),
                brier_after=round(brier_a, 4),
                ece_before=0.0,
                ece_after=0.0,
            )

        with torch.enable_grad():
            t_after, report = self.fit_logits(logits_list, labels, initial_temperature=t_before)
        model.jev_head.set_temperature(t_after, mode=mode)
        return report
