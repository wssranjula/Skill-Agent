"""Central catalogue of tools that skills may request via ``allowed-tools``.

A SKILL.md never contains code; it only *names* the tools its subagent may use.
This registry maps those names to real Agent Framework ``FunctionTool`` objects.
To give skills a new capability, register a function here (or call
``registry.register`` from your own module) and reference its name in a skill.
"""

from __future__ import annotations

import ast
import copy
import operator
import re
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

from agent_framework import FunctionTool, tool


class ToolRegistry:
    """Name -> FunctionTool lookup used when spawning skill subagents."""

    def __init__(self) -> None:
        self._tools: dict[str, FunctionTool] = {}

    def register(self, func: Callable[..., Any] | FunctionTool, *, name: str | None = None) -> FunctionTool:
        fn_tool = func if isinstance(func, FunctionTool) else tool(func, name=name)
        key = name or fn_tool.name
        if key in self._tools:
            raise ValueError(f"Tool '{key}' is already registered")
        self._tools[key] = fn_tool
        return fn_tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def resolve(
        self,
        names: Iterable[str],
        *,
        max_invocations: int | None = None,
        max_invocation_exceptions: int | None = None,
    ) -> tuple[list[FunctionTool], list[str]]:
        """Return (fresh tool copies, names that are unknown).

        Each call returns new ``FunctionTool`` instances because the framework's
        ``max_invocations`` / ``max_invocation_exceptions`` counters live on the tool
        instance for its whole lifetime. Fresh copies make those limits apply per
        subagent run instead of accumulating across every request.
        """
        found: list[FunctionTool] = []
        missing: list[str] = []
        for n in names:
            proto = self._tools.get(n)
            if proto is None:
                missing.append(n)
                continue
            t = copy.copy(proto)
            t.invocation_count = 0
            t.invocation_exception_count = 0
            t.max_invocations = max_invocations
            t.max_invocation_exceptions = max_invocation_exceptions
            found.append(t)
        return found, missing


def parse_allowed_tools(value: str | None) -> list[str]:
    """Parse the ``allowed-tools`` frontmatter field.

    The Agent Skills spec says space-delimited; comma-delimited is accepted too.
    Duplicates are removed while preserving order.
    """
    if not value:
        return []
    seen: dict[str, None] = {}
    for part in re.split(r"[\s,]+", value.strip()):
        if part:
            seen.setdefault(part, None)
    return list(seen)


# --------------------------------------------------------------------------- #
# Built-in tools
# --------------------------------------------------------------------------- #

WORKSPACE = Path.cwd()


def _safe_path(relative: str) -> Path:
    p = (WORKSPACE / relative).resolve()
    if WORKSPACE.resolve() not in (p, *p.parents):
        raise ValueError(f"Path '{relative}' is outside the workspace")
    return p


def list_files(
    directory: Annotated[str, "Directory relative to the workspace root"] = ".",
) -> str:
    """List files and folders in a workspace directory."""
    d = _safe_path(directory)
    if not d.is_dir():
        return f"Not a directory: {directory}"
    entries = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name))
    return "\n".join(f"{'[dir] ' if e.is_dir() else ''}{e.relative_to(WORKSPACE)}" for e in entries
                     if not e.name.startswith(".")) or "(empty)"


def read_file(
    path: Annotated[str, "File path relative to the workspace root"],
    max_chars: Annotated[int, "Maximum characters to return"] = 20_000,
) -> str:
    """Read a UTF-8 text file from the workspace."""
    p = _safe_path(path)
    if not p.is_file():
        return f"File not found: {path}"
    return p.read_text(encoding="utf-8", errors="replace")[:max_chars]


def write_file(
    path: Annotated[str, "File path relative to the workspace root"],
    content: Annotated[str, "Full text content to write"],
) -> str:
    """Create or overwrite a text file in the workspace."""
    p = _safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}"


def search_text(
    pattern: Annotated[str, "Regular expression to search for"],
    directory: Annotated[str, "Directory relative to the workspace root"] = ".",
) -> str:
    """Search workspace text files for a regex; returns file:line: text matches."""
    rx = re.compile(pattern)
    hits: list[str] = []
    for f in _safe_path(directory).rglob("*"):
        if not f.is_file() or any(part.startswith(".") for part in f.relative_to(WORKSPACE).parts):
            continue
        try:
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{f.relative_to(WORKSPACE)}:{i}: {line.strip()}")
                    if len(hits) >= 200:
                        return "\n".join(hits) + "\n... (truncated)"
        except (UnicodeDecodeError, OSError):
            continue
    return "\n".join(hits) or "No matches"


_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.BitXor: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculate(expression: Annotated[str, "Arithmetic expression, e.g. '(3 + 4) * 2 ** 3'"]) -> str:
    """Safely evaluate an arithmetic expression. Supports + - * / // % ** and ^ (power)."""
    try:
        return str(_eval(ast.parse(expression, mode="eval")))
    except Exception as exc:  # noqa: BLE001 - report to the model
        return (
            f"Error: could not evaluate {expression!r} ({exc}). Use numbers, parentheses and "
            "+ - * / // % ** (^ is also accepted as power). Fix the expression and call calculate again."
        )


def current_time() -> str:
    """Return the current UTC date and time in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for fn in (list_files, read_file, write_file, search_text, calculate, current_time):
        registry.register(fn)
    return registry
