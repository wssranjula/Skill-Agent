"""Per-request trace of subagent activity and guardrail events.

A ``RunTrace`` is bound to a ``ContextVar`` for the duration of one orchestrator
request, so concurrent API requests each collect their own trace.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GuardrailEvent:
    rule: str
    scope: str  # "orchestrator" or a skill name
    detail: str


@dataclass
class ToolCallRecord:
    tool: str
    arguments: dict[str, Any]
    status: str
    duration_ms: float


@dataclass
class SubagentRun:
    skill: str
    task: str
    tools_granted: list[str]
    max_tool_calls: int
    timeout_seconds: float
    status: str = "running"  # running | ok | timeout | error
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    duration_ms: float = 0.0
    events: list[GuardrailEvent] = field(default_factory=list)

    def add_tool_call(self, tool: str, arguments: dict[str, Any], status: str, seconds: float) -> None:
        self.tool_calls.append(ToolCallRecord(tool, arguments, status, round(seconds * 1000, 1)))

    def add_event(self, event: GuardrailEvent) -> None:
        self.events.append(event)
        record_event(event)

    def finish(self, status: str) -> None:
        self.status = status
        self.duration_ms = round((time.perf_counter() - self.started) * 1000, 1)


@dataclass
class RunTrace:
    subagents: list[SubagentRun] = field(default_factory=list)
    events: list[GuardrailEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def sub(s: SubagentRun) -> dict[str, Any]:
            d = asdict(s)
            d.pop("started")
            d.pop("events")
            return d

        return {"subagents": [sub(s) for s in self.subagents], "guardrail_events": [asdict(e) for e in self.events]}


_current: ContextVar[RunTrace | None] = ContextVar("skill_orchestrator_trace", default=None)


@contextlib.contextmanager
def tracing() -> Iterator[RunTrace]:
    trace = RunTrace()
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)


def current_trace() -> RunTrace | None:
    return _current.get()


def record_event(event: GuardrailEvent) -> None:
    t = _current.get()
    if t is not None:
        t.events.append(event)
