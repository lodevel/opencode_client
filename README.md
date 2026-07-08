# opencode_client

A **Qt-free, host-agnostic** OpenCode LLM client, shared by the desktop Workflow
Editor and the TrackerSite web plugin. The HTTP client + prompt/response/token
logic (the *Model*) is reused verbatim across both; each host only supplies its
own **`ServerLifecycle`** — how (and where) an `opencode serve` process is
started.

## Why

The desktop editor and the web plugin both drive OpenCode. Rather than fork the
protocol/prompt/parse code twice, it lives here once. The only host-specific
concern — spawning the server (WSL on Windows, a native process on Linux, or
attaching to a shared remote) — is isolated behind a small ABC.

## Layout

| Module | Content |
|---|---|
| `backend_base` | `LLMBackend` ABC, `LLMRequest`/`LLMResponse`/`LLMTask`/`LLMProposal`, `NoneBackend` |
| `prompt_builder` | `PromptBuilder`, task-prompt assembly |
| `response_parser` | `ResponseParser` (JSON-envelope + plain-text) |
| `client` | `OpenCodeBackend`, `OpenCodeConfig` — the HTTP/session/send/parse/streaming client |
| `lifecycle` | `ServerLifecycle` ABC + `SubprocessServerLifecycle` / `RemoteServerLifecycle` / `ServerPool` |
| `mcp_config` | MCP config helpers |

## The lifecycle seam

```python
from opencode_client import OpenCodeBackend, OpenCodeConfig
from opencode_client import (
    SubprocessServerLifecycle,  # spawn opencode serve
    RemoteServerLifecycle,      # attach to a running/shared server
    ServerPool,                 # one lifecycle per key (e.g. per project)
)

# Native Linux: spawn a server in a project dir.
backend = OpenCodeBackend(
    OpenCodeConfig(model="anthropic/claude-3-5-sonnet"),
    lifecycle=SubprocessServerLifecycle(project_cwd="/path/to/project"),
)

# Windows/WSL desktop: same client, WSL spawn.
backend = OpenCodeBackend(
    cfg,
    lifecycle=SubprocessServerLifecycle(
        project_cwd=cfg.working_directory,
        command_prefix=[cfg.wsl_path, "bash", "-ic"],
        shell_wrap=True,
        env_inline={"OPENCODE_ENABLE_EXA": "1"},
        health_path="/health",
    ),
)

# Attach to an already-running / shared server (never spawns).
backend = OpenCodeBackend(cfg, lifecycle=RemoteServerLifecycle("http://host:4096"))
```

The **model is chosen per message** (it rides each request body), so switching
models never respawns the server — one server per project (or one shared server)
serves every model.

## Install

```bash
pip install -e .        # or add the repo root to sys.path
```

Only dependency: `requests`. No Qt, no Flask.

## Tests

```bash
python -m pytest tests
```

The client tests run against a tiny in-process mock OpenCode HTTP server — no
real `opencode` binary required.

## Consumers

- **Desktop** — `test_procedure_generation_helper/workflow_editor/llm/` re-exports
  these types and injects a WSL `SubprocessServerLifecycle`. See that repo's
  `docs/plans/opencode_client_migration.md`.
- **Web** — `trackersite` `submodules/test_framework` `backend_mode == "opencode"`
  (`WebOpenCodeBackend`) attaches to a configured URL or spawns one native server
  per project via a `ServerPool`.
