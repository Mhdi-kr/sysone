"""FastAPI server + interactive Playground UI for SysOne."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from sysone.modeling import QwenJevForDecision

UI_HTML_PATH = Path(__file__).parent / "ui.html"


class DecideRequest(BaseModel):
    state: str = Field(..., min_length=1, description="Input context / state text.")
    questions: dict[str, dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="Map of question names to Jev primitive specs (`choice`, `score`, `noul`).",
    )
    scoring_mode: str | None = Field(
        default=None,
        description="Optional override: `prefix_cache` (default) or `masked_pack`.",
    )


def create_app(
    model: QwenJevForDecision,
    tokenizer: Any,
    model_name: str = "sysone",
    head_loaded: bool = False,
) -> FastAPI:
    """Create a FastAPI app serving the SysOne `/v1/decide` API and Playground UI."""
    app = FastAPI(
        title="SysOne Decision API",
        version="0.1.0",
        description="Single-prefill System-One decision engine supporting Choice, Score, and Noul primitives.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def playground_ui() -> HTMLResponse:
        return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": model_name,
            "device": str(model.device),
            "head_loaded": head_loaded,
            "temperatures": {
                "choice": round(float(model.jev_head.get_temperature("choice").item()), 4),
                "score": round(float(model.jev_head.get_temperature("score").item()), 4),
                "noul": round(float(model.jev_head.get_temperature("noul").item()), 4),
            },
        }

    @app.post("/v1/decide")
    def decide(req: DecideRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            result = model.decide_questions(
                state=req.state,
                questions=req.questions,
                tokenizer=tokenizer,
                scoring_mode=req.scoring_mode,
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = result.to_dict()
        payload["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return payload

    return app
