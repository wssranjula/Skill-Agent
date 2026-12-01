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

    # same session continues; client-chosen new id starts a session; delete works
    sid = body["session_id"]
    assert client.post("/v1/chat", json={"message": "again", "session_id": sid}).status_code == 200
    r = client.post("/v1/chat", json={"message": "x", "session_id": "my-new-conv"})
    assert r.status_code == 200 and r.json()["session_id"] == "my-new-conv"
    assert client.delete(f"/v1/sessions/{sid}").status_code == 204
    assert client.post("/v1/chat", json={"message": "x", "session_id": "bad id!"}).status_code == 422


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


def test_standard_chat_interface():
    """POST /chat  {message, session_id, context} -> {response}"""
    seen: list[Call] = []

    def script(call: Call):
        seen.append(call)
        return math_script(call)

    app = create_app(orchestrator_client=FakeChatClient(script), subagent_client=FakeChatClient(script),
                     skills_dir=ROOT / "skills")
    with TestClient(app) as c:
        r = c.post("/chat", json={"message": "compute (3+4)*8", "session_id": "conv-1",
                                  "context": {"user": {"name": "Ana"}, "locale": "en-US"}})
        assert r.status_code == 200, r.text
        assert r.json() == {"response": "Answer: 56"}
        # context reached the orchestrator as a separate message before the user's message
        texts = [m.text for m in seen[0].messages if m.role == "user"]
        assert '"name": "Ana"' in texts[-2] and texts[-2].startswith("<request_context>")
        assert texts[-1] == "compute (3+4)*8"
        # session_id required; context optional
        assert c.post("/chat", json={"message": "hi"}).status_code == 422
        assert c.post("/chat", json={"message": "hi", "session_id": "conv-1"}).status_code == 200
