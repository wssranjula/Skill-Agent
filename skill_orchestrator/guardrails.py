"""Guardrails for the orchestrator and its skill subagents.

Built on Agent Framework's own mechanisms:

* ``FunctionInvocationConfiguration`` (per chat client): caps on model round-trips
  (``max_iterations``), total tool calls (``max_function_calls``), wall-clock budget
  (``max_duration_seconds``) and ``max_consecutive_errors_per_request``. When a cap is
  hit the framework stops calling tools and forces the model to answer.
* ``FunctionTool.max_invocations`` / ``max_invocation_exceptions``: per-tool limits.
  Tools are copied per subagent spawn so these counters are per subagent run.
* ``AgentMiddleware``: input validation before the orchestrator runs.
* ``FunctionMiddleware``: per-subagent tool-call budget (overridable per skill)
  and tracing of every tool a subagent executes.

Per-skill overrides go in SKILL.md ``metadata``::

    metadata:
      max-tool-calls: "5"
      timeout-seconds: "30"
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from agent_framework import (
    AgentContext,
    AgentMiddleware,
    FunctionInvocationContext,
    FunctionMiddleware,
    Message,
)

from .trace import GuardrailEvent, SubagentRun, record_event


class GuardrailViolation(Exception):
    """Raised when a request is rejected before any model call (e.g. input too long)."""

    def __init__(self, rule: str, detail: str) -> None:
        super().__init__(f"{rule}: {detail}")
        self.rule = rule
        self.detail = detail


@dataclass
class Guardrails:
    # ---- orchestrator (applied to the orchestrator's chat client) ----
    orchestrator_max_iterations: int = 12
    orchestrator_max_function_calls: int = 25
    orchestrator_max_duration_seconds: float = 300.0
    max_delegations_per_request: int = 6

    # ---- subagents (applied to the subagent chat client + per spawn) ----
    subagent_max_iterations: int = 8
    subagent_max_tool_calls: int = 12          # per subagent run (middleware, per-skill overridable)
    subagent_timeout_seconds: float = 90.0     # per subagent run (per-skill overridable)
    per_tool_max_invocations: int | None = 8   # FunctionTool.max_invocations, per subagent run
    per_tool_max_exceptions: int | None = 3    # FunctionTool.max_invocation_exceptions
    max_consecutive_errors: int = 3

    # ---- input ----
    max_input_chars: int = 8_000
    max_context_chars: int = 16_000            # serialized JSON `context` on the API
    blocked_input_patterns: list[str] = field(default_factory=list)

    @classmethod
    def from_env(cls, prefix: str = "GUARDRAIL_") -> Guardrails:
        """Override any field with an env var, e.g. GUARDRAIL_SUBAGENT_MAX_TOOL_CALLS=5."""
        g = cls()
        for f in fields(cls):
            raw = os.getenv(prefix + f.name.upper())
            if raw is None or raw == "":
                continue
            current = getattr(g, f.name)
            if isinstance(current, list):
                value: Any = [p for p in raw.split("||") if p]
            elif raw.lower() == "none":
                value = None
            elif isinstance(current, float):
                value = float(raw)
            else:
                value = int(raw)
            setattr(g, f.name, value)
        return g

    def orchestrator_invocation_config(self) -> dict[str, Any]:
        return {
            "max_iterations": self.orchestrator_max_iterations,
            "max_function_calls": self.orchestrator_max_function_calls,
            "max_duration_seconds": self.orchestrator_max_duration_seconds,
            "max_consecutive_errors_per_request": self.max_consecutive_errors,
        }

    def subagent_invocation_config(self) -> dict[str, Any]:
        return {
            "max_iterations": self.subagent_max_iterations,
            # Hard backstop across one subagent request; the per-run budget middleware is the primary cap.
            "max_function_calls": self.subagent_max_tool_calls + 2,
            "max_duration_seconds": self.subagent_timeout_seconds,
            "max_consecutive_errors_per_request": self.max_consecutive_errors,
        }


def apply_invocation_limits(client: Any, config: Mapping[str, Any]) -> None:
    """Set FunctionInvocationConfiguration limits on a chat client (in place)."""
    fic = getattr(client, "function_invocation_configuration", None)
    if fic is None:
        raise TypeError(f"{type(client).__name__} has no function invocation layer; cannot apply guardrails")
    fic.update(config)


@dataclass
class SkillLimits:
    max_tool_calls: int
    timeout_seconds: float

    @classmethod
    def for_skill(cls, metadata: Mapping[str, str] | None, g: Guardrails) -> SkillLimits:
        """Per-skill overrides may only tighten, never loosen, the global limits."""
        md = metadata or {}

        def pick(key: str, default: float, cast: Callable[[str], float]) -> float:
            try:
                return min(cast(md[key]), default) if key in md else default
            except ValueError:
                return default

        return cls(
            max_tool_calls=int(pick("max-tool-calls", g.subagent_max_tool_calls, int)),
            timeout_seconds=pick("timeout-seconds", g.subagent_timeout_seconds, float),
        )


class InputGuardrailMiddleware(AgentMiddleware):
    """Reject oversized or blocked user input before the orchestrator calls the model."""

    def __init__(self, guardrails: Guardrails) -> None:
        self._g = guardrails
        self._patterns = [re.compile(p, re.IGNORECASE) for p in guardrails.blocked_input_patterns]

    async def process(self, context: AgentContext, call_next: Callable[[], Awaitable[None]]) -> None:
        user_text = _last_user_text(context.messages)
        if len(user_text) > self._g.max_input_chars:
            self._violate("max_input_chars", f"input is {len(user_text)} chars; limit is {self._g.max_input_chars}")
        for p in self._patterns:
            if p.search(user_text):
                self._violate("blocked_input_pattern", "input matches a blocked pattern")
        await call_next()

    @staticmethod
    def _violate(rule: str, detail: str) -> None:
        record_event(GuardrailEvent(rule=rule, scope="orchestrator", detail=detail))
        raise GuardrailViolation(rule, detail)


def _last_user_text(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    for m in reversed(list(messages or [])):
        if isinstance(m, str):
            return m
        if isinstance(m, Message) and m.role == "user":
            return m.text or ""
    return ""


class ToolCallBudgetMiddleware(FunctionMiddleware):
    """Per-subagent-run tool budget + tracing of each tool call.

    When the budget is spent, the call is short-circuited with a message telling
    the model to finish, so the subagent degrades gracefully instead of crashing.
    """

    def __init__(self, run: SubagentRun, max_tool_calls: int) -> None:
        self._run = run
        self._max = max_tool_calls
        self._count = 0

    async def process(self, context: FunctionInvocationContext, call_next: Callable[[], Awaitable[None]]) -> None:
        name = context.function.name
        if self._count >= self._max:
            detail = f"budget of {self._max} tool calls exhausted; blocked call to '{name}'"
            self._run.add_event(GuardrailEvent(rule="subagent_max_tool_calls", scope=self._run.skill, detail=detail))
            context.result = (
                f"Guardrail: tool-call budget ({self._max}) exhausted. Do not call more tools; "
                "give your best final answer now with the information you already have."
            )
            return
        self._count += 1
        started = time.perf_counter()
        status = "ok"
        try:
            await call_next()
        except Exception:
            status = "error"
            raise
        finally:
            self._run.add_tool_call(name, dict(context.arguments or {}), status, time.perf_counter() - started)
