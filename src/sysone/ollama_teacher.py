"""Remote Ollama teacher backend for single-pass Qwen4-35B-A3B soft-target generation."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch

from sysone.distill import (
    DecisionExample,
    TeacherLabelingReport,
    TeacherSoftTarget,
    save_teacher_targets_jsonl,
)


class OllamaJevTeacher:
    """Queries a remote/private-network Ollama `qwen4` server to emit Jev soft targets.

    Scoring strategy (automatic):
      1. **Logprobs mode (preferred, single-token readout):** Calls Ollama `/api/generate`
         with `num_predict=1, logprobs=True, top_logprobs=20, raw=True` for each
         `(state, option)` pair and computes `logp("Yes") - logp("No")` directly—matching
         the exact zero-shot Jev surgical probe with zero autoregressive generation.
      2. **JSON-scores fallback:** If the Ollama server version does not return `logprobs`,
         falls back to a compact JSON probability prompt (`format="json"`, `temperature=0`).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        probe_suffix: str = "\nIs this the single best tool for the request? Answer Yes or No.\nAnswer:",
        timeout: float = 120.0,
        temperature: float = 1.0,
        comparative_mode: bool = True,
        num_permutations: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.probe_suffix = probe_suffix
        self.timeout = timeout
        self.temperature = max(float(temperature), 1e-4)
        self.comparative_mode = comparative_mode
        self.num_permutations = max(int(num_permutations), 1)
        self._logprobs_supported: bool | None = None

    def _post_json(self, endpoint: str, payload: dict[str, Any], max_retries: int = 4) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        body = json.dumps(payload).encode("utf-8")
        # Bypass any macOS/OS system HTTP proxy for direct private-network Ollama calls
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with opener.open(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_exc = RuntimeError(f"Ollama HTTP {exc.code} at {url}: {detail}")
                if exc.code in (500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise last_exc from exc
            except urllib.error.URLError as exc:
                last_exc = RuntimeError(f"Could not reach Ollama at {url}: {exc.reason}")
                if attempt < max_retries - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise last_exc from exc
        raise last_exc or RuntimeError(f"Ollama request failed at {url}")

    @staticmethod
    def _extract_yes_no_logit_diff(resp: dict[str, Any]) -> float | None:
        """Extract `logp(Yes) - logp(No)` from Ollama `/api/generate` logprobs payload."""
        lp_entries = resp.get("logprobs")
        if not lp_entries or not isinstance(lp_entries, list):
            return None
        first = lp_entries[0]
        top = first.get("top_logprobs") or []
        if not top:
            return None

        yes_lp: float | None = None
        no_lp: float | None = None
        min_lp = -15.0

        for item in top:
            tok = str(item.get("token", "")).strip().lower()
            val = float(item.get("logprob", -15.0))
            min_lp = min(min_lp, val)
            if tok == "yes" and (yes_lp is None or val > yes_lp):
                yes_lp = val
            elif tok == "no" and (no_lp is None or val > no_lp):
                no_lp = val

        if yes_lp is None and no_lp is None:
            return None
        floor = min_lp - 2.0
        return float((yes_lp if yes_lp is not None else floor) - (no_lp if no_lp is not None else floor))

    def _score_option_logprobs(self, state: str, option: str) -> float | None:
        prompt = f"{state.rstrip()}\nOption: {option}{self.probe_suffix}"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "raw": True,
            "think": False,
            "logprobs": True,
            "top_logprobs": 20,
            "options": {
                "num_predict": 1,
                "temperature": 0.0,
            },
        }
        resp = self._post_json("/api/generate", payload)
        return self._extract_yes_no_logit_diff(resp)

    def _score_example_json_fallback(self, ex: DecisionExample) -> tuple[list[float], list[float]]:
        """Fallback when Ollama server does not expose `logprobs`."""
        numbered = "\n".join(f"{i}: {opt}" for i, opt in enumerate(ex.options))
        prompt = (
            f"{ex.state}\n\n"
            f"Candidate options:\n{numbered}\n\n"
            f"Return ONLY a JSON object with a single key \"probabilities\" mapping to a list of "
            f"{len(ex.options)} floats summing to 1.0 representing the calibrated probability of each option."
        )
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 128},
        }
        resp = self._post_json("/api/generate", payload)
        raw_text = resp.get("response", "{}")
        parsed = json.loads(raw_text)
        probs = parsed.get("probabilities")
        if not isinstance(probs, list) or len(probs) != len(ex.options):
            raise ValueError(f"Unexpected JSON probabilities from Ollama: {raw_text}")
        probs_t = torch.tensor([max(float(p), 1e-6) for p in probs], dtype=torch.float32)
        probs_t = probs_t / probs_t.sum()
        logits_t = probs_t.log()
        return [float(v) for v in probs_t.tolist()], [float(v) for v in logits_t.tolist()]

    @staticmethod
    def _extract_letter_logprobs(resp: dict[str, Any], letters: list[str]) -> list[float] | None:
        """Extract logprobs for option letters `['A', 'B', ...]` from Ollama logprobs."""
        lp_entries = resp.get("logprobs")
        if not lp_entries or not isinstance(lp_entries, list):
            return None
        top = lp_entries[0].get("top_logprobs") or []
        if not top:
            return None

        wanted = {l.upper(): None for l in letters}
        min_lp = -15.0
        for item in top:
            tok = str(item.get("token", "")).strip().upper()
            val = float(item.get("logprob", -15.0))
            min_lp = min(min_lp, val)
            if tok in wanted and (wanted[tok] is None or val > wanted[tok]):
                wanted[tok] = val

        if all(v is None for v in wanted.values()):
            return None
        floor = min_lp - 2.0
        return [float(wanted[l.upper()] if wanted[l.upper()] is not None else floor) for l in letters]

    def _score_comparative_logprobs(self, ex: DecisionExample) -> tuple[list[float], list[float]] | None:
        """Score all options side-by-side with permutation averaging for order invariance."""
        k = len(ex.options)
        if k < 2 or k > 10:
            return None
        letters = [chr(ord("A") + i) for i in range(k)]

        # Build permutations (original + reversed for unordered choice; original only for ordered score)
        perms: list[list[int]] = [list(range(k))]
        if ex.mode == "choice" and self.num_permutations >= 2:
            perms.append(list(reversed(range(k))))

        prob_accum = torch.zeros(k, dtype=torch.float32)
        for perm in perms:
            lines = "\n".join(f"{letters[pos]}. {ex.options[orig_i]}" for pos, orig_i in enumerate(perm))
            prompt = (
                f"{ex.state.rstrip()}\n\n"
                f"Options:\n{lines}\n\n"
                f"Reply with ONLY the single letter ({', '.join(letters)}) of the best option.\nAnswer:"
            )
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "raw": True,
                "think": False,
                "logprobs": True,
                "top_logprobs": 20,
                "options": {"num_predict": 1, "temperature": 0.0},
            }
            resp = self._post_json("/api/generate", payload)
            letter_lps = self._extract_letter_logprobs(resp, letters)
            if letter_lps is None:
                return None
            p_perm = torch.softmax(torch.tensor(letter_lps, dtype=torch.float32) / self.temperature, dim=-1)
            for pos, orig_i in enumerate(perm):
                prob_accum[orig_i] += p_perm[pos]

        probs_avg = (prob_accum / len(perms)).clamp(min=1e-6)
        probs_avg = probs_avg / probs_avg.sum()
        logits_avg = probs_avg.log()
        return [float(v) for v in probs_avg.tolist()], [float(v) for v in logits_avg.tolist()]

    def score_example(self, ex: DecisionExample) -> tuple[list[float], list[float]]:
        """Return `(probabilities, logits)` for a single `DecisionExample`."""
        if self._logprobs_supported is not False:
            # Comparative side-by-side scoring with permutation averaging for multi-option choice/score
            if self.comparative_mode and ex.mode in ("choice", "score") and 2 <= len(ex.options) <= 10:
                comp = self._score_comparative_logprobs(ex)
                if comp is not None:
                    self._logprobs_supported = True
                    return comp

            logits: list[float] = []
            ok = True
            for opt in ex.options:
                diff = self._score_option_logprobs(ex.state, opt)
                if diff is None:
                    ok = False
                    break
                logits.append(diff)
            if ok:
                self._logprobs_supported = True
                lg_t = torch.tensor(logits, dtype=torch.float32)
                if ex.mode in ("choice", "score"):
                    p_t = torch.softmax(lg_t / self.temperature, dim=-1)
                else:
                    p_t = torch.sigmoid(lg_t / self.temperature)
                return [float(v) for v in p_t.tolist()], logits
            self._logprobs_supported = False

        return self._score_example_json_fallback(ex)

    def generate_targets(
        self,
        examples: list[DecisionExample],
        output_jsonl: str | Path | None = None,
    ) -> tuple[list[TeacherSoftTarget], TeacherLabelingReport]:
        """Run Ollama Qwen4 teacher over `examples` and save `TeacherSoftTarget` JSONL."""
        targets: list[TeacherSoftTarget] = []
        t0 = time.perf_counter()
        labeled_total = 0
        labeled_correct = 0

        # Resume from existing JSONL if partially completed
        out_path = Path(output_jsonl) if output_jsonl is not None else None
        if out_path is not None and out_path.exists():
            from sysone.distill import load_teacher_targets_jsonl
            existing = load_teacher_targets_jsonl(out_path)
            if len(existing) <= len(examples):
                targets.extend(existing)
                for item in existing:
                    if item.label is not None:
                        labeled_total += 1
                        if item.teacher_chosen_index == item.label:
                            labeled_correct += 1
                if existing:
                    print(f"  [Ollama {self.model}] resuming from {len(existing)}/{len(examples)} cached targets", flush=True)

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            file_mode = "a" if targets else "w"
            out_file = out_path.open(file_mode, encoding="utf-8")
        else:
            out_file = None

        try:
            for idx in range(len(targets), len(examples)):
                ex = examples[idx]
                probs, logits = self.score_example(ex)
                if (idx + 1) % 10 == 0 or (idx + 1) == len(examples):
                    mode_tag = "logprobs" if self._logprobs_supported else "json_fallback"
                    print(f"  [Ollama {self.model} ({mode_tag})] scored {idx + 1}/{len(examples)}", flush=True)
                p_t = torch.tensor(probs, dtype=torch.float32)
                if ex.mode in ("noul", "proposition") and len(probs) == 1:
                    p_yes = float(probs[0])
                    chosen_idx = 1 if p_yes >= 0.5 else 0
                    conf = max(p_yes, 1.0 - p_yes)
                    p_c = min(max(p_yes, 1e-12), 1.0 - 1e-12)
                    entropy = float(-(p_c * math.log(p_c) + (1.0 - p_c) * math.log(1.0 - p_c)))
                else:
                    chosen_idx = int(torch.argmax(p_t).item())
                    conf = float(p_t[chosen_idx].item())
                    p_clamped = p_t.clamp(min=1e-12)
                    entropy = float((-(p_clamped * p_clamped.log()).sum()).item())

                item = TeacherSoftTarget(
                    state=ex.state,
                    options=list(ex.options),
                    teacher_probs=probs,
                    teacher_logits=logits,
                    teacher_chosen_index=chosen_idx,
                    teacher_confidence=conf,
                    teacher_entropy=entropy,
                    mode=ex.mode,
                    label=ex.label,
                    example_id=ex.example_id or f"ex_{idx:04d}",
                )
                targets.append(item)
                if out_file is not None:
                    out_file.write(json.dumps(item.to_dict()) + "\n")
                    out_file.flush()
                if ex.label is not None:
                    labeled_total += 1
                    if chosen_idx == ex.label:
                        labeled_correct += 1
        finally:
            if out_file is not None:
                out_file.close()

        elapsed = max(time.perf_counter() - t0, 1e-9)
        n = len(targets)
        saved_path: str | None = str(out_path) if out_path is not None else None

        report = TeacherLabelingReport(
            num_examples=n,
            total_time_sec=round(elapsed, 4),
            avg_latency_ms=round((elapsed / max(n, 1)) * 1000.0, 3),
            throughput_examples_per_sec=round(n / elapsed, 2),
            mean_confidence=round(sum(t.teacher_confidence for t in targets) / max(n, 1), 4),
            mean_entropy=round(sum(t.teacher_entropy for t in targets) / max(n, 1), 4),
            teacher_accuracy_on_labeled=(
                round(labeled_correct / labeled_total, 4) if labeled_total > 0 else None
            ),
            output_jsonl=saved_path,
        )
        return targets, report
