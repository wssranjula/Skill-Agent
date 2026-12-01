"""Context provider that exposes skills as on-demand subagents.

Agent Framework's built-in ``SkillsProvider`` *loads* a skill's instructions into
the calling agent's own context. This provider does the opposite: the
orchestrator only ever sees each skill's name and description, and a
``delegate_to_skill`` tool. Calling that tool spawns a brand-new subagent built
from the skill's SKILL.md (instructions + allowed tools), runs the task in
isolation, and returns the subagent's final answer.

Skills are re-discovered on every orchestrator run, so dropping a new folder
containing a SKILL.md into a skills directory makes a new subagent available
immediately, without restarting or changing code.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any
from xml.sax.saxutils import escape as xml_escape

from agent_framework import (
    AgentSession,
    ContextProvider,
    FileSkillsSource,
    FunctionTool,
    SessionContext,
    Skill,
    SkillsSourceContext,
    SupportsAgentRun,
    tool,
)

from .subagent_factory import SubagentFactory, SubagentSpec
from .trace import GuardrailEvent, current_trace, record_event

logger = logging.getLogger(__name__)

CATALOG_INSTRUCTIONS = """\
## Specialist subagents (skills)

You can delegate work to specialist subagents. Each one is created on demand from a
skill definition and has its own instructions and tool set. You do NOT have their
tools yourself; call `delegate_to_skill` with the skill name and a complete,
self-contained task description (the subagent cannot see this conversation).
Delegate whenever a task matches a skill's description; you may call several
skills in sequence and combine their results. If no skill fits, answer directly.

<available_skills>
{skills}
</available_skills>
"""

SpawnListener = Callable[[SubagentSpec, str], None]
ResultListener = Callable[[SubagentSpec, str], None]


class SkillSubagentProvider(ContextProvider):
    DEFAULT_SOURCE_ID = "skill_subagents"

    def __init__(
        self,
        skill_paths: str | Path | Sequence[str | Path],
        factory: SubagentFactory,
        *,
        source_id: str = DEFAULT_SOURCE_ID,
        on_spawn: SpawnListener | None = None,
        on_result: ResultListener | None = None,
    ) -> None:
        super().__init__(source_id)
        # Scripts in skill folders are not executed by this provider: subagents get
        # capabilities only through allowed-tools, so disable script discovery.
        self._source = FileSkillsSource(skill_paths, script_extensions=())
        self._factory = factory
        self._on_spawn = on_spawn
        self._on_result = on_result

    async def discover(self, agent: SupportsAgentRun | None = None, session: AgentSession | None = None) -> list[Skill]:
        skills = await self._source.get_skills(SkillsSourceContext(agent=agent, session=session))
        return sorted(skills, key=lambda s: s.frontmatter.name)

    async def before_run(
        self,
        *,
        agent: SupportsAgentRun,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
    ) -> None:
        skills = await self.discover(agent, session)
        if not skills:
            return
        context.extend_instructions(self.source_id, self._catalog(skills))
        context.extend_tools(self.source_id, [self._delegate_tool(skills)])

    @staticmethod
    def _catalog(skills: Sequence[Skill]) -> str:
        lines = []
        for s in skills:
            lines.append(
                "  <skill>\n"
                f"    <name>{xml_escape(s.frontmatter.name)}</name>\n"
                f"    <description>{xml_escape(s.frontmatter.description)}</description>\n"
                "  </skill>"
            )
        return CATALOG_INSTRUCTIONS.format(skills="\n".join(lines))

    def _delegate_tool(self, skills: Sequence[Skill]) -> FunctionTool:
        """Build the per-run delegate tool. A fresh tool (and counter) is made every run."""
        by_name = {s.frontmatter.name: s for s in skills}
        names = ", ".join(by_name)
        max_delegations = self._factory.guardrails.max_delegations_per_request
        delegations = 0

        async def delegate_to_skill(
            skill_name: Annotated[str, "Name of the skill/subagent to run (see available_skills)"],
            task: Annotated[str, "Complete, self-contained task for the subagent, including all needed context"],
        ) -> str:
            nonlocal delegations
            skill = by_name.get(skill_name)
            if skill is None:
                return f"Unknown skill '{skill_name}'. Available skills: {names}"
            if delegations >= max_delegations:
                record_event(GuardrailEvent(
                    rule="max_delegations_per_request",
                    scope="orchestrator",
                    detail=f"blocked delegation to '{skill_name}' after {max_delegations} subagents",
                ))
                return (
                    f"Guardrail: the limit of {max_delegations} subagent delegations for this request is reached. "
                    "Do not delegate again; answer the user with the results you already have."
                )
            delegations += 1

            subagent, spec, run = await self._factory.create(skill, task)
            trace = current_trace()
            if trace is not None:
                trace.subagents.append(run)
            logger.info("Spawned subagent '%s' with tools %s", spec.name, spec.tool_names)
            if self._on_spawn:
                self._on_spawn(spec, task)

            try:
                response = await asyncio.wait_for(subagent.run(task), timeout=run.timeout_seconds)
            except asyncio.TimeoutError:
                run.finish("timeout")
                run.add_event(GuardrailEvent(
                    rule="subagent_timeout", scope=spec.name, detail=f"exceeded {run.timeout_seconds}s"
                ))
                return f"Subagent '{spec.name}' was stopped after {run.timeout_seconds}s (timeout guardrail)."
            except Exception as exc:  # noqa: BLE001 - surface failures to the orchestrator
                run.finish("error")
                logger.exception("Subagent '%s' failed", spec.name)
                return f"Subagent '{spec.name}' failed: {exc}"

            run.finish("ok")
            text = response.text or "(subagent returned no text)"
            if self._on_result:
                self._on_result(spec, text)
            return text

        return tool(
            delegate_to_skill,
            description=(
                "Spawn a specialist subagent from a skill definition and have it perform a task. "
                f"Returns the subagent's final answer. Available skills: {names}."
            ),
        )
