"""FastAPI server for the skill orchestrator.

    python server.py                       # http://127.0.0.1:8000/docs  (HOST/PORT/RELOAD env vars)
    uvicorn server:app --reload            # same, with auto-reload

Endpoints
    POST   /chat                    standard interface: {message, session_id, context} -> {response}
    POST   /v1/chat                 same, plus subagent trace and guardrail events
    GET    /v1/skills               skills -> subagent tool sets and limits
    GET    /v1/guardrails           active guardrail configuration
    DELETE /v1/sessions/{id}        drop a conversation
    GET    /healthz

Set SERVER_API_KEY to require an ``X-API-Key`` header on /v1/* routes.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agent_framework import AgentSession, Content, Message, SupportsChatGetResponse
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from skill_orchestrator import Guardrails, GuardrailViolation, build_default_registry, build_orchestrator, tracing
from skill_orchestrator.llm import create_chat_client
from skill_orchestrator.tool_registry import ToolRegistry


# --------------------------------------------------------------------------- #
# Session store
# --------------------------------------------------------------------------- #
@dataclass
class _Entry:
    session: AgentSession
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_used: float = field(default_factory=time.monotonic)


class SessionStore:
    """In-memory sessions with TTL and size cap. Swap for Redis/Cosmos history in production."""

    def __init__(self, max_sessions: int = 500, ttl_seconds: float = 3600) -> None:
        self._items: dict[str, _Entry] = {}
        self._max = max_sessions
        self._ttl = ttl_seconds

    def get_or_create(self, session_id: str | None, factory) -> tuple[str, _Entry]:
        """Return the session for ``session_id``, creating it if new (client-chosen ids are allowed)."""
        self._evict()
        session_id = session_id or uuid.uuid4().hex
        entry = self._items.get(session_id)
        if entry is None:
            entry = _Entry(factory())
            self._items[session_id] = entry
        entry.last_used = time.monotonic()
        return session_id, entry

    def delete(self, session_id: str) -> bool:
        return self._items.pop(session_id, None) is not None

    def _evict(self) -> None:
        now = time.monotonic()
        for sid in [k for k, v in self._items.items() if now - v.last_used > self._ttl and not v.lock.locked()]:
            del self._items[sid]
        while len(self._items) >= self._max:
            oldest = min(self._items, key=lambda k: self._items[k].last_used)
            del self._items[oldest]


# --------------------------------------------------------------------------- #
# API models
# --------------------------------------------------------------------------- #
SESSION_ID_PATTERN = r"^[A-Za-z0-9._:\-]{1,128}$"


class StandardChatRequest(BaseModel):
    """Standard chat interface: POST /chat."""

    message: str = Field(min_length=1, examples=["How many seconds are in 3.5 days?"])
    session_id: str = Field(pattern=SESSION_ID_PATTERN, examples=["user-42-conv-1"],
                            description="Conversation id chosen by the caller; a new id starts a new conversation")
    context: dict[str, Any] | None = Field(default=None, examples=[{"user": {"name": "Ana"}, "locale": "en-US"}],
                                           description="Arbitrary JSON made available to the orchestrator")


class StandardChatResponse(BaseModel):
    response: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, examples=["How many seconds are in 3.5 days?"])
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN,
                                   description="Omit to start a new conversation")
    context: dict[str, Any] | None = None
    include_trace: bool = True


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    trace: dict[str, Any] | None = None
    duration_ms: float


class SkillInfo(BaseModel):
    name: str
    description: str
    tools: list[str]
    unknown_tools: list[str]
    max_tool_calls: int
    timeout_seconds: float


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #
def create_app(
    *,
    orchestrator_client: SupportsChatGetResponse | None = None,
    subagent_client: SupportsChatGetResponse | None = None,
    skills_dir: str | Path | None = None,
    guardrails: Guardrails | None = None,
    registry: ToolRegistry | None = None,
) -> FastAPI:
    load_dotenv()
    g = guardrails or Guardrails.from_env()
    skills_dir = skills_dir or os.getenv("SKILLS_DIR", "skills")
    api_key = os.getenv("SERVER_API_KEY")
    request_timeout = g.orchestrator_max_duration_seconds + 30
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        orch = orchestrator_client or create_chat_client()
        sub = subagent_client or (create_chat_client() if orchestrator_client is None else orchestrator_client)
        agent, provider = build_orchestrator(
            orch, skills_dir, subagent_client=sub, guardrails=g, registry=registry or build_default_registry()
        )
        state.update(agent=agent, provider=provider, sessions=SessionStore())
        yield
        state.clear()

    app = FastAPI(title="Skill Orchestrator", version="1.0.0", lifespan=lifespan)

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and not (x_api_key and secrets.compare_digest(x_api_key, api_key)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing X-API-Key")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    def build_messages(message: str, context: dict[str, Any] | None) -> list[Message] | str:
        if not context:
            return message
        ctx = json.dumps(context, ensure_ascii=False, default=str)
        if len(ctx) > g.max_context_chars:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                {"guardrail": "max_context_chars", "detail": f"context is {len(ctx)} chars; limit is {g.max_context_chars}"},
            )
        return [
            Message(role="user", contents=[Content.from_text(f"<request_context>\n{ctx}\n</request_context>")]),
            Message(role="user", contents=[Content.from_text(message)]),
        ]

    async def run_chat(message: str, session_id: str | None, context: dict[str, Any] | None):
        """Shared by /chat and /v1/chat: session lookup, locking, guardrail/timeout mapping, tracing."""
        agent = state["agent"]
        payload = build_messages(message, context)
        session_id, entry = state["sessions"].get_or_create(session_id, agent.create_session)
        if entry.lock.locked():
            raise HTTPException(status.HTTP_409_CONFLICT, "this session is already processing a message")
        started = time.perf_counter()
        async with entry.lock:
            with tracing() as trace:
                try:
                    response = await asyncio.wait_for(agent.run(payload, session=entry.session), timeout=request_timeout)
                except GuardrailViolation as exc:
                    raise HTTPException(
                        status.HTTP_422_UNPROCESSABLE_ENTITY, {"guardrail": exc.rule, "detail": exc.detail}
                    ) from exc
                except asyncio.TimeoutError as exc:
                    raise HTTPException(
                        status.HTTP_504_GATEWAY_TIMEOUT, f"request exceeded {request_timeout:.0f}s"
                    ) from exc
        return session_id, response.text or "", trace, round((time.perf_counter() - started) * 1000, 1)

    @app.post("/chat", response_model=StandardChatResponse, dependencies=[Depends(require_key)],
              summary="Standard chat interface")
    async def standard_chat(req: StandardChatRequest) -> StandardChatResponse:
        _, text, _, _ = await run_chat(req.message, req.session_id, req.context)
        return StandardChatResponse(response=text)

    @app.post("/v1/chat", response_model=ChatResponse, dependencies=[Depends(require_key)],
              summary="Chat with subagent trace and guardrail events")
    async def chat(req: ChatRequest) -> ChatResponse:
        session_id, text, trace, ms = await run_chat(req.message, req.session_id, req.context)
        return ChatResponse(
            session_id=session_id,
            reply=text,
            trace=trace.to_dict() if req.include_trace else None,
            duration_ms=ms,
        )

    @app.get("/v1/skills", response_model=list[SkillInfo], dependencies=[Depends(require_key)])
    async def list_skills() -> list[SkillInfo]:
        provider = state["provider"]
        out = []
        for skill in await provider.discover():
            spec = await provider._factory.build_spec(skill)  # noqa: SLF001
            out.append(SkillInfo(
                name=spec.name,
                description=spec.description,
                tools=spec.tool_names,
                unknown_tools=spec.missing_tools,
                max_tool_calls=spec.limits.max_tool_calls,
                timeout_seconds=spec.limits.timeout_seconds,
            ))
        return out

    @app.get("/v1/guardrails", dependencies=[Depends(require_key)])
    async def get_guardrails() -> dict[str, Any]:
        return asdict(g)

    @app.delete("/v1/sessions/{session_id}", status_code=204, dependencies=[Depends(require_key)])
    async def delete_session(session_id: str) -> None:
        if not state["sessions"].delete(session_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown session")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "").lower() in {"1", "true", "yes"},
    )
