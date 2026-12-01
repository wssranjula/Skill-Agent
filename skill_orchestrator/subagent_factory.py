"""Turn a SKILL.md into a live Agent Framework subagent.

The skill's frontmatter supplies the subagent's ``name`` and ``description``,
its ``allowed-tools`` list selects tools from the :class:`ToolRegistry`, and the
markdown body becomes the subagent's system instructions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from agent_framework import Agent, FunctionTool, Skill, SupportsChatGetResponse, tool

from .guardrails import Guardrails, SkillLimits, ToolCallBudgetMiddleware
from .tool_registry import ToolRegistry, parse_allowed_tools
from .trace import SubagentRun

logger = logging.getLogger(__name__)

SUBAGENT_PREAMBLE = """\
You are the "{name}" specialist subagent, spawned by an orchestrator to handle one task.
Follow the skill instructions below. Use only the tools you have been given.
When finished, reply with a complete, self-contained result for the orchestrator;
it cannot see your intermediate steps.
"""


def strip_frontmatter(raw: str) -> str:
    """Return the markdown body of a SKILL.md (everything after the YAML block)."""
    text = raw.lstrip("﻿")
    if text.startswith("---"):
        parts = text.split("\n---", 1)
        if len(parts) == 2:
            body = parts[1]
            return body.split("\n", 1)[1] if "\n" in body else ""
    return text


async def skill_body(skill: Skill) -> str:
    raw = getattr(skill, "_content", None)  # FileSkill keeps the raw SKILL.md text
    if isinstance(raw, str):
        return strip_frontmatter(raw).strip()
    return (await skill.get_content()).strip()


@dataclass
class SubagentSpec:
    """Everything needed to instantiate a subagent; handy for inspection/tests."""

    name: str
    description: str
    instructions: str
    tool_names: list[str]
    tools: list[FunctionTool] = field(default_factory=list)
    missing_tools: list[str] = field(default_factory=list)
    limits: SkillLimits | None = None


class SubagentFactory:
    def __init__(
        self,
        client: SupportsChatGetResponse,
        registry: ToolRegistry,
        guardrails: Guardrails | None = None,
    ) -> None:
        self._client = client
        self._registry = registry
        self.guardrails = guardrails or Guardrails()

    async def build_spec(self, skill: Skill) -> SubagentSpec:
        fm = skill.frontmatter
        requested = parse_allowed_tools(fm.allowed_tools)
        g = self.guardrails
        tools, missing = self._registry.resolve(
            requested, max_invocations=g.per_tool_max_invocations, max_invocation_exceptions=g.per_tool_max_exceptions
        )
        if missing:
            logger.warning("Skill '%s' requested unknown tools %s; they were not granted", fm.name, missing)

        resource_tool = self._resource_tool(skill)
        if resource_tool is not None:
            tools.append(resource_tool)

        instructions = SUBAGENT_PREAMBLE.format(name=fm.name) + "\n# Skill instructions\n\n" + await skill_body(skill)
        resources = getattr(skill, "_resources", [])
        if resources:
            listing = "\n".join(f"- {r.name}" for r in resources)
            instructions += (
                "\n\n# Bundled resources\nRead these with the `read_skill_resource` tool when relevant:\n" + listing
            )

        return SubagentSpec(
            name=fm.name,
            description=fm.description,
            instructions=instructions,
            tool_names=[t.name for t in tools],
            tools=tools,
            missing_tools=missing,
            limits=SkillLimits.for_skill(fm.metadata, g),
        )

    async def create(self, skill: Skill, task: str) -> tuple[Agent, SubagentSpec, SubagentRun]:
        """Build a fresh subagent (with its own tool copies and budget) for one task."""
        spec = await self.build_spec(skill)
        assert spec.limits is not None
        run = SubagentRun(
            skill=spec.name,
            task=task,
            tools_granted=spec.tool_names,
            max_tool_calls=spec.limits.max_tool_calls,
            timeout_seconds=spec.limits.timeout_seconds,
        )
        agent = Agent(
            self._client,
            spec.instructions,
            name=spec.name,
            description=spec.description,
            tools=spec.tools or None,
            middleware=[ToolCallBudgetMiddleware(run, spec.limits.max_tool_calls)],
        )
        return agent, spec, run

    @staticmethod
    def _resource_tool(skill: Skill) -> FunctionTool | None:
        """Give a subagent read access to files bundled in its own skill folder."""
        if not getattr(skill, "_resources", None):
            return None

        async def read_skill_resource(name: str) -> str:
            """Read a resource file bundled with this skill (e.g. references/guide.md)."""
            resource = await skill.get_resource(name)
            if resource is None:
                return f"Resource '{name}' not found"
            return str(await resource.read())

        return tool(read_skill_resource)
