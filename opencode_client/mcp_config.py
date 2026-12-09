"""Pure helpers for the OpenCode MCP server blocks (``local`` servers OpenCode starts).

No I/O, no Qt — just the config-dict shapes, so the wiring is fully unit-testable. Every path is
taken as given: the host knows where OpenCode runs and spells ``python`` (``command[0]``, which
OpenCode starts) for it, and the other paths for that interpreter, which reads them.
"""

from __future__ import annotations


def build_pdf_tools_mcp_block(
    python: str,
    mcp_script: str,
    documents_dir: str,
    rules_dir: str,
    *,
    project_rules_dir: str = "",
) -> dict:
    """Return the ``mcp`` entry for the ``pdf_tools`` local server: *python* runs the
    script with ``--documents-dir`` (datasheets), ``--rules-dir`` (procedure grammar) and,
    with a project, ``--project-rules-dir`` (its own rule documents). Merge the returned
    dict into the master opencode.json's ``mcp`` object.
    """
    return {
        "pdf_tools": {
            "type": "local",
            "command": [
                python,
                mcp_script,
                "--documents-dir",
                documents_dir,
                "--rules-dir",
                rules_dir,
            ]
            + (["--project-rules-dir", project_rules_dir] if project_rules_dir else []),
            "enabled": True,
        }
    }


def build_project_tools_mcp_block(
    python: str,
    mcp_script: str,
    odb_tgz: str,
    *,
    project_root: str = "",
) -> dict:
    """Return the ``mcp`` entry for the ``project_tools`` local server.

    Mirrors :func:`build_pdf_tools_mcp_block`: *python* runs the script with
    ``--odb-tgz``. The server exposes the project-data tools (netlist/BOM/components)
    the LLM PULLs. A project root lets the server resolve the current board at each
    request; otherwise the supplied archive is used directly.
    Merge the returned dict into the master opencode.json's ``mcp`` object.
    """
    return {
        "project_tools": {
            "type": "local",
            "command": [
                python,
                mcp_script,
                "--odb-tgz",
                odb_tgz,
            ]
            + (["--project-root", project_root] if project_root else []),
            "enabled": True,
        }
    }


def build_run_skill_mcp_block(
    python: str,
    mcp_script: str,
    server_port_file: str,
    skills_file: str,
    secret: str,
    universe_file: str = "",
    max_depth: int = 3,
) -> dict:
    """Return the ``mcp`` entry for the ``run_skill`` infra server (skill-invokes-skill).

    Mirrors :func:`build_project_tools_mcp_block` but carries the extra host state run_skill needs:
    ``--server-port-file`` (``{"port": N}``, which the host writes at each server start — the server
    reads its own port from it at call time, because the port is OS-assigned AFTER this config is
    written), ``--skills-file`` (the JSON ``{skill id: folder}`` map the host keeps current, read at
    call time to resolve a child ``skill_id``), ``--max-depth``, and the HMAC secret via the block
    ``environment`` as ``RUN_SKILL_SECRET`` (a host whose OpenCode starts the interpreter across a
    boundary adds what carries it across). A blank secret makes every call fail-closed. Merge into
    the master opencode.json's ``mcp`` object."""
    cmd = [
        python,
        mcp_script,
        "--server-port-file",
        server_port_file,
        "--max-depth",
        str(max_depth),
    ]
    if universe_file:
        cmd += ["--universe-file", universe_file]
    cmd += ["--skills-file", skills_file]
    return {
        "run_skill": {
            "type": "local",
            "command": cmd,
            "enabled": True,
            "environment": {"RUN_SKILL_SECRET": secret},
        }
    }


def build_skill_tools_mcp_block(
    server_name: str,
    python: str,
    mcp_script: str,
    tools_dir: str,
) -> dict:
    """Return the ``mcp`` entry for ONE tool folder, served by the generic
    ``_skill_tools_mcp.py`` (``--tools-dir`` the folder).

    Replaces the per-tool block builders for skill-owned + common tools: one
    generic script backs every folder, varying only by ``--tools-dir``. Mirrors
    :func:`build_project_tools_mcp_block`.

    ``server_name`` is the block key — and is ALSO the per-request override
    namespace (OpenCode names the tool ``<server_name>_<tool>``) and the gate
    universe key, so block/override/universe can never drift. Merge the returned
    dict into the master opencode.json's ``mcp`` object.
    """
    return {
        server_name: {
            "type": "local",
            "command": [
                python,
                mcp_script,
                "--tools-dir",
                tools_dir,
            ],
            "enabled": True,
        }
    }


def skill_tool_overrides(active_servers, universe) -> dict:
    """Per-request on/off for EVERY skill-owned tool in ``universe``.

    OpenCode's tool override is ADDITIVE — a tool NOT listed keeps its registered
    ``enabled`` default — so to scope tools to the active skill we must emit an
    EXPLICIT bool for every tool of every registered skill-owned server: ``True``
    for a server the active skill declared, ``False`` for all others (this is what
    stops one skill from seeing another skill's tools).

    ``universe`` is ``{server: [tool names]}`` (see
    :func:`procedo.studio.authoring.tool_folders.build_skill_tools_universe`);
    ``active_servers`` is the active skill's declared ``mcp_tools`` list. Keys are
    ``f"{server}_{tool}"`` to match OpenCode's ``<server>_<tool>`` namespacing.
    """
    active = set(active_servers or ())
    return {
        f"{server}_{tool}": (server in active)
        for server, tools in (universe or {}).items()
        for tool in tools
    }
