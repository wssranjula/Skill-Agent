"""Offline end-to-end tests: real Agent Framework agents/harness, scripted model."""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import pytest

from skill_orchestrator import build_default_registry, build_orchestrator, parse_allowed_tools
from skill_orchestrator.skill_subagents import SkillSubagentProvider
from skill_orchestrator.subagent_factory import SubagentFactory
from tests.fake_client import Call, FakeChatClient, call_tool, say

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.asyncio


def is_orchestrator(call: Call) -> bool:
    return "delegate_to_skill" in call.tool_names


def write_skill(root: Path, name: str, description: str, tools: str, body: str) -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\nallowed-tools: {tools}\n---\n\n{textwrap.dedent(body)}"
    )


async def test_orchestrator_spawns_subagent_from_skill_md() -> None:
    def script(call: Call):
        if is_orchestrator(call):
            if not call.tool_results():
                return call_tool("delegate_to_skill", "d1", skill_name="math-solver", task="What is (3+4)*8?")
            return say(f"Final: {call.tool_results()[-1].result}")
        # --- subagent turn ---
        if not call.tool_results():
            return call_tool("calculate", "c1", expression="(3+4)*8")
        return say(f"The answer is {call.tool_results()[-1].result}")

    client = FakeChatClient(script)
    spawned = []
    agent, _ = build_orchestrator(client, ROOT / "skills", on_spawn=lambda spec, task: spawned.append((spec, task)))
    response = await agent.run("compute (3+4)*8", session=agent.create_session())

    assert response.text == "Final: The answer is 56"
    # the subagent was created from skills/math-solver/SKILL.md
    spec, task = spawned[0]
    assert spec.name == "math-solver" and task == "What is (3+4)*8?"
    sub_calls = [c for c in client.calls if not is_orchestrator(c)]
    assert sub_calls, "subagent never called the model"
    # ...with ONLY the tools listed in allowed-tools
    assert sub_calls[0].tool_names == ["calculate"]
    # ...and with the SKILL.md body as its instructions (frontmatter stripped)
    assert "Compute every number with the `calculate` tool" in sub_calls[0].system
    assert "allowed-tools:" not in sub_calls[0].system
    # the orchestrator itself only sees the catalog, never skill bodies or skill tools
    orch = client.calls[0]
    assert "<name>math-solver</name>" in orch.system
    assert "Compute every number" not in orch.system
    assert "calculate" not in orch.tool_names


async def test_new_skill_becomes_subagent_without_restart(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    shutil.copytree(ROOT / "skills" / "math-solver", skills / "math-solver")

    def script(call: Call):
        if is_orchestrator(call):
            if "<name>clock</name>" in call.system and not call.tool_results():
                return call_tool("delegate_to_skill", "d1", skill_name="clock", task="What time is it?")
            return say("done")
        if not call.tool_results():
            return call_tool("current_time", "t1")
        return say("It is now")

    client = FakeChatClient(script)
    agent, _ = build_orchestrator(client, skills)
    session = agent.create_session()

    await agent.run("hi", session=session)
    assert "<name>clock</name>" not in client.calls[-1].system

    # Introduce a new skill at runtime: just drop a SKILL.md in the folder.
    write_skill(skills, "clock", "Tells the current time.", "current_time", "# Clock\nAlways call current_time.")
    await agent.run("what time is it?", session=session)

    sub_calls = [c for c in client.calls if not is_orchestrator(c)]
    assert sub_calls and sub_calls[0].tool_names == ["current_time"]
    assert "Always call current_time." in sub_calls[0].system


async def test_unknown_tools_are_not_granted(tmp_path: Path) -> None:
    write_skill(tmp_path, "risky", "Wants a tool that does not exist.", "calculate, rm_rf", "Body")
    factory = SubagentFactory(FakeChatClient(lambda c: say("x")), build_default_registry())
    provider = SkillSubagentProvider(tmp_path, factory)
    (skill,) = await provider.discover()
    spec = await factory.build_spec(skill)
    assert spec.tool_names == ["calculate"]
    assert spec.missing_tools == ["rm_rf"]


async def test_skill_resources_are_readable_by_subagent() -> None:
    def script(call: Call):
        if is_orchestrator(call):
            if not call.tool_results():
                return call_tool("delegate_to_skill", "d1", skill_name="technical-writer", task="read the style guide")
            return say(str(call.tool_results()[-1].result))
        if not call.tool_results():
            return call_tool("read_skill_resource", "r1", name="references/style-guide.md")
        return say(str(call.tool_results()[-1].result))

    client = FakeChatClient(script)
    agent, _ = build_orchestrator(client, ROOT / "skills")
    response = await agent.run("go", session=agent.create_session())
    assert "Use sentence-case headings" in response.text
    sub = next(c for c in client.calls if not is_orchestrator(c))
    assert sub.tool_names == ["current_time", "read_file", "read_skill_resource", "write_file"]


async def test_unknown_skill_name_is_reported_to_orchestrator() -> None:
    def script(call: Call):
        if not call.tool_results():
            return call_tool("delegate_to_skill", "d1", skill_name="nope", task="x")
        return say(str(call.tool_results()[-1].result))

    agent, _ = build_orchestrator(FakeChatClient(script), ROOT / "skills")
    response = await agent.run("go", session=agent.create_session())
    assert response.text.startswith("Unknown skill 'nope'")


def test_parse_allowed_tools() -> None:
    assert parse_allowed_tools("a b,c  a") == ["a", "b", "c"]
    assert parse_allowed_tools(None) == []
