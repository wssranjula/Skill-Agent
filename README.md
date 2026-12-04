# Skill Orchestrator (Microsoft Agent Framework)

An orchestrator agent, built with Agent Framework's `create_harness_agent`, whose
skills are **not** loaded into its own context. Instead, each `SKILL.md` is a
blueprint for a **subagent that is created at runtime**:

| SKILL.md field   | Becomes the subagent's…                                   |
|------------------|-----------------------------------------------------------|
| `name`           | agent name (and the id the orchestrator delegates to)     |
| `description`    | catalogue entry the orchestrator uses for routing         |
| `allowed-tools`  | tool set (resolved from the tool registry; nothing else)  |
| markdown body    | system instructions                                       |
| bundled files    | readable via a scoped `read_skill_resource` tool          |

```
user ─▶ orchestrator (harness agent: todos, mode, approvals, compaction)
           │  sees: <available_skills> catalogue + delegate_to_skill tool
           ▼
     delegate_to_skill("math-solver", task)
           │  1. re-scan skills/ (FileSkillsSource)
           │  2. build Agent(instructions=SKILL.md body, tools=allowed-tools)
           │  3. run task in isolation, return final text
           ▼
     math-solver subagent ──▶ calculate()
```

## Adding a skill = adding a subagent

Create `skills/<name>/SKILL.md`. No code changes or restarts are needed; skills
are discovered again on every orchestrator turn.

```markdown
---
name: release-notes
description: Drafts release notes from a changelog file. Use when asked for release notes.
allowed-tools: read_file write_file current_time
---

# Release notes writer
1. Read the changelog the task names...
```

Rules (Agent Skills spec): `name` is lowercase letters, numbers and hyphens, and
must match the folder name. `allowed-tools` is space- or comma-separated. Unknown
tool names are logged and not granted.

### Adding a new tool

Skills can only use tools from the registry. Add a typed, docstringed function in
`skill_orchestrator/tool_registry.py` and register it in `build_default_registry()`.
You can also pass your own `ToolRegistry` to `build_orchestrator(registry=...)`.

Built-in tools: `list_files`, `read_file`, `write_file`, `search_text`,
`calculate`, `current_time`.

## Guardrails

All built on Agent Framework mechanisms; configure via `Guardrails(...)` or `GUARDRAIL_*` env vars (see `.env.example`).

| Guardrail | Scope | Mechanism | Default |
|---|---|---|---|
| `orchestrator_max_iterations` / `_max_function_calls` / `_max_duration_seconds` | orchestrator request | `FunctionInvocationConfiguration` on the orchestrator client | 12 / 25 / 300s |
| `max_delegations_per_request` | subagents spawned per request | per-run delegate tool counter | 6 |
| `subagent_max_iterations`, client `max_function_calls`, `max_duration_seconds` | each subagent | `FunctionInvocationConfiguration` on the subagent client | 8 / budget+2 / timeout |
| `subagent_max_tool_calls` | each subagent run | `FunctionMiddleware` budget (graceful: model told to finish) | 12 |
| `subagent_timeout_seconds` | each subagent run | `asyncio.wait_for` + client time budget | 90s |
| `per_tool_max_invocations` / `per_tool_max_exceptions` | each tool, per subagent run | `FunctionTool.max_invocations` / `max_invocation_exceptions` on fresh tool copies | 8 / 3 |
| `max_consecutive_errors` | both | `FunctionInvocationConfiguration` | 3 |
| `max_input_chars`, `blocked_input_patterns` | user input | `AgentMiddleware` -> `GuardrailViolation` (HTTP 422) | 8000 / none |

Skills can **tighten** (never loosen) their own limits in SKILL.md:

```yaml
metadata:
  max-tool-calls: "5"
  timeout-seconds: "30"
```

Pass a separate `subagent_client` to `build_orchestrator` (the CLI and server do) so orchestrator and subagent client-level caps are independent.

## HTTP API (FastAPI)

```bash
python main.py                     # docs at http://127.0.0.1:8000/docs (PORT/HOST/RELOAD env vars)
curl -s -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "How many seconds are in 3.5 days?", "session_id": "demo-1", "context": {"user": {"name": "Ana"}}}'
# {"response": "Hello Ana! There are 302,400 seconds in 3.5 days."}
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | **Standard interface**: `{message, session_id, context}` -> `{response}` |
| POST | `/v1/chat` | `{message, session_id?, context?}` -> `{session_id, reply, trace, duration_ms}` |
| GET | `/v1/skills` | skills -> subagent tools and limits |
| GET | `/v1/guardrails` | active guardrail config |
| DELETE | `/v1/sessions/{id}` | drop a conversation |
| GET | `/healthz` | liveness |

`trace` lists each subagent spawned (skill, tools granted, every tool call with args/status/duration, status `ok|timeout|error`) and any `guardrail_events`. `session_id` is chosen by the caller (`[A-Za-z0-9._:-]`, max 128); a new id starts a conversation, the same id continues it. `context` is any JSON object; it is given to the orchestrator as a `<request_context>` block (treated as data) and limited by `max_context_chars`. With `/v1/chat`, omit `session_id` to get a generated one; set `SERVER_API_KEY` to require an `X-API-Key` header. Sessions are in memory (TTL 1h); use a persistent history provider for multi-instance deployments.

## Run

```bash
source .venv/bin/activate          # Python 3.12 venv
pip install -r requirements.txt     # runtime only; use requirements-dev.txt to also get test deps
cp .env.example .env               # set LLM_PROVIDER + key (OpenAI model defaults to gpt-4o-mini)
python main.py                     # start the HTTP API on port 8000
python cli.py --list-skills        # show skills -> subagent tool sets
python cli.py                      # interactive terminal chat
python cli.py "How many seconds are in 3.5 days?"
pytest                             # offline end-to-end tests (scripted model)
```

## Layout

- `skill_orchestrator/skill_subagents.py`: `SkillSubagentProvider`, a context provider that injects the catalogue and the `delegate_to_skill` tool
- `skill_orchestrator/subagent_factory.py`: builds an `Agent` from a skill
- `skill_orchestrator/tool_registry.py`: tool registry and built-in tools
- `skill_orchestrator/orchestrator.py`: `build_orchestrator()` (harness agent)
- `skill_orchestrator/guardrails.py`: guardrail config + middleware
- `skill_orchestrator/trace.py`: per-request trace of subagents and guardrail events
- `main.py`: entry point, starts the HTTP API (uvicorn, port 8000)
- `server.py`: FastAPI app
- `cli.py`: interactive terminal chat / one-shot / `--list-skills`
- `skills/`: sample skills (`code-explorer`, `math-solver`, `technical-writer`)
