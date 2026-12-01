"""Scripted chat client for offline tests: real Agent Framework tool loop, fake model."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agent_framework import BaseChatClient, ChatResponse, Content, FunctionInvocationLayer, Message

Script = Callable[["Call"], Message]


class Call:
    def __init__(self, messages: Sequence[Message], options: Mapping[str, Any]) -> None:
        self.messages = list(messages)
        self.options = dict(options)
        self.tool_names = sorted(getattr(t, "name", str(t)) for t in (options.get("tools") or []))
        self.system = "\n".join(m.text or "" for m in self.messages if m.role == "system")
        self.system += "\n" + str(options.get("instructions") or "")

    def tool_results(self) -> list[Content]:
        return [c for m in self.messages for c in m.contents if c.type == "function_result"]


class FakeChatClient(FunctionInvocationLayer, BaseChatClient):
    def __init__(self, script: Script, calls: list[Call] | None = None) -> None:
        super().__init__()
        self.script = script
        self.calls: list[Call] = calls if calls is not None else []

    async def _inner_get_response(self, *, messages, stream, options, **kwargs):  # type: ignore[override]
        call = Call(messages, options)
        self.calls.append(call)
        return ChatResponse(messages=[self.script(call)])


def say(text: str) -> Message:
    return Message(role="assistant", contents=[Content.from_text(text)])


def call_tool(name: str, call_id: str, /, **arguments: Any) -> Message:
    return Message(role="assistant", contents=[Content.from_function_call(call_id, name, arguments=json.dumps(arguments))])
