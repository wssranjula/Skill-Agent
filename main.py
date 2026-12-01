"""Interactive CLI for the skill orchestrator.

    python main.py                       # chat REPL
    python main.py "summarise README.md" # one-shot
    python main.py --list-skills         # show discovered skills -> subagents
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from dotenv import load_dotenv

from skill_orchestrator import Guardrails, GuardrailViolation, SubagentSpec, build_default_registry, build_orchestrator, tracing
from skill_orchestrator.llm import create_chat_client
from skill_orchestrator.subagent_factory import SubagentFactory


def on_spawn(spec: SubagentSpec, task: str) -> None:
    print(f"\n  ↳ spawning subagent [{spec.name}] tools={spec.tool_names or 'none'}")
    if spec.missing_tools:
        print(f"    (unknown tools not granted: {spec.missing_tools})")
    print(f"    task: {task[:160]}{'…' if len(task) > 160 else ''}")


def on_result(spec: SubagentSpec, text: str) -> None:
    print(f"  ↳ [{spec.name}] finished ({len(text)} chars)")


async def list_skills(skills_dir: str) -> None:
    factory = SubagentFactory(client=None, registry=build_default_registry())  # type: ignore[arg-type]
    from skill_orchestrator.skill_subagents import SkillSubagentProvider

    provider = SkillSubagentProvider(skills_dir, factory)
    skills = await provider.discover()
    if not skills:
        print(f"No skills found in {skills_dir}/")
    for s in skills:
        spec = await factory.build_spec(s)
        print(f"- {spec.name}: {spec.description}")
        print(f"    tools: {spec.tool_names or 'none'}" + (f"  (unknown: {spec.missing_tools})" if spec.missing_tools else ""))


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", nargs="*", help="One-shot prompt (omit for interactive mode)")
    parser.add_argument("--skills", default="skills", help="Skills directory (default: ./skills)")
    parser.add_argument("--provider", help="openai | azure | anthropic (default: $LLM_PROVIDER or openai)")
    parser.add_argument("--list-skills", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    if not args.verbose:
        logging.getLogger("agent_framework").setLevel(logging.ERROR)

    if args.list_skills:
        await list_skills(args.skills)
        return

    agent, _ = build_orchestrator(
        create_chat_client(args.provider),
        args.skills,
        subagent_client=create_chat_client(args.provider),  # separate client => separate guardrail caps
        guardrails=Guardrails.from_env(),
        on_spawn=on_spawn,
        on_result=on_result,
    )
    session = agent.create_session()

    if args.prompt:
        print((await agent.run(" ".join(args.prompt), session=session)).text)
        return

    print("Skill orchestrator ready. Add skills to ./skills at any time. Ctrl-D to exit.")
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        with tracing() as trace:
            try:
                response = await agent.run(user, session=session)
            except GuardrailViolation as exc:
                print(f"\n[guardrail] {exc}")
                continue
        print(f"\norchestrator> {response.text}")
        for e in trace.events:
            print(f"  [guardrail:{e.rule}] {e.scope}: {e.detail}")


if __name__ == "__main__":
    asyncio.run(main())
