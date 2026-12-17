"""Tests for the Qwen4-Jev FastAPI server and Playground UI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from sysone import QwenJevForDecision
from sysone.server import create_app


def test_server_health_ui_and_decide_endpoint(tiny_qwen3_student, tokenizer) -> None:
    model = QwenJevForDecision.from_model(tiny_qwen3_student, tokenizer=tokenizer, zero_shot_init=True)
    app = create_app(model=model, tokenizer=tokenizer, model_name="tiny-qwen3-test", head_loaded=True)
    client = TestClient(app)

    # UI HTML served at root
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "SysOne" in ui_resp.text

    # Health check
    health = client.get("/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "ok"
    assert h_data["model_name"] == "tiny-qwen3-test"
    assert h_data["head_loaded"] is True

    # Multi-primitive /v1/decide
    resp = client.post(
        "/v1/decide",
        json={
            "state": "Customer needs an urgent refund for a double charge.",
            "questions": {
                "team": {"type": "choice", "instructions": "Route ticket", "criteria": ["billing", "support"]},
                "urgent": {"type": "noul", "instructions": "Is this urgent?"},
                "severity": {"type": "score", "instructions": "Rate severity", "criteria": ["low", "med", "high"]},
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prefill_count"] == 1
    assert body["num_questions"] == 3
    assert body["num_total_branches"] == 6
    assert body["latency_ms"] >= 0.0
    assert body["results"]["team"]["type"] == "choice"
    assert body["results"]["urgent"]["type"] == "noul"
    assert body["results"]["severity"]["type"] == "score"
