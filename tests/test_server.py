"""API tests with FastAPI TestClient and the scripted model."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server import create_app
from skill_orchestrator import Guardrails
from tests.fake_client import Call, FakeChatClient, call_tool, say
from tests.test_orchestrator import is_orchestrator

ROOT = Path(__file__).resolve().parents[1]


def math_script(call: Call):
    if is_orchestrator(call):
        if not call.tool_results():
            return call_tool("delegate_to_skill", "d1", skill_name="math-solver", task="(3+4)*8")
        return say(f"Answer: {call.tool_results()[-1].result}")
    if not call.tool_results():
        return call_tool("calculate", "c1", expression="(3+4)*8")
    return say(str(call.tool_results()[-1].result))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("SERVER_API_KEY", raising=False)
    calls: list[Call] = []
    app = create_app(
        orchestrator_client=FakeChatClient(math_script, calls),
        subagent_client=FakeChatClient(math_script, calls),
        skills_dir=ROOT / "skills",
        guardrails=Guardrails(max_input_chars=100),
    )
    with TestClient(app) as c:
        yield c


def test_chat_returns_reply_and_trace(client):
    r = client.post("/v1/chat", json={"message": "compute (3+4)*8"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reply"] == "Answer: 56"
    sub = body["trace"]["subagents"][0]
    assert sub["skill"] == "math-solver" and sub["tools_granted"] == ["calculate"]
    assert sub["tool_calls"][0]["tool"] == "calculate" and sub["status"] == "ok"

    # same session continues; unknown session is 404; delete works
    sid = body["session_id"]
    assert client.post("/v1/chat", json={"message": "again", "session_id": sid}).status_code == 200
    assert client.post("/v1/chat", json={"message": "x", "session_id": "nope"}).status_code == 404
    assert client.delete(f"/v1/sessions/{sid}").status_code == 204


def test_input_guardrail_returns_422(client):
    r = client.post("/v1/chat", json={"message": "x" * 101})
    assert r.status_code == 422
    assert r.json()["detail"]["guardrail"] == "max_input_chars"


def test_skills_and_guardrails_endpoints(client):
    skills = {s["name"]: s for s in client.get("/v1/skills").json()}
    assert skills["math-solver"]["tools"] == ["calculate"]
    assert client.get("/v1/guardrails").json()["max_input_chars"] == 100


def test_api_key(monkeypatch):
    monkeypatch.setenv("SERVER_API_KEY", "s3cret")
    app = create_app(orchestrator_client=FakeChatClient(math_script), subagent_client=FakeChatClient(math_script),
                     skills_dir=ROOT / "skills")
    with TestClient(app) as c:
        assert c.get("/v1/skills").status_code == 401
        assert c.get("/v1/skills", headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/healthz").status_code == 200
