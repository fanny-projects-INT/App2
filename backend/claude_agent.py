"""Lab assistant built on the Claude Agent SDK (2026-12-04).

The agent runs inside the FastAPI process and streams events to the browser:
- its only tools are the lab-agent tools below (read-only repositories, read-only data,
  Python, figures for the page); no shell, no file writes. Since 2026-12-17 Python runs on
  the host with NAS read access (execution.backend: local, lab-agent/execution/local_backend.py);
  the Docker container remains available with backend: docker;
- team knowledge lives in lab-agent/claude_workspace (CLAUDE.md + .claude/skills/*/SKILL.md);
- the Claude CLI used by the SDK gets an isolated config dir, so it never reads the host
  user's Claude settings or credentials; it needs ANTHROPIC_API_KEY.

To revert: restore backend/main.py from .backup/claude-agent-2026-12-04 (the old
/api/agent/messages route and backend/agent_bridge.py are untouched).
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Iterator

from dashboard.app_config import load_secrets


ROOT = Path(__file__).resolve().parents[1]
LAB_AGENT = ROOT / "lab-agent"
CONFIG = LAB_AGENT / "config" / "settings.yaml"
WORKSPACE = LAB_AGENT / "claude_workspace"
CLAUDE_HOME = ROOT / ".lab-agent-claude"
MODEL = os.getenv("LAB_AGENT_CLAUDE_MODEL", "claude-sonnet-5-5")
EFFORT = os.getenv("LAB_AGENT_CLAUDE_EFFORT", "low")
MAX_TURNS = 60
MAX_BUDGET_USD = float(os.getenv("LAB_AGENT_MAX_BUDGET_USD", "3"))
MAX_CONCURRENT = 4
FIGURE_MARKER = "PLOTLY_FIGURE:"
TOOL_RESULT_LIMIT = 60_000

log = logging.getLogger("lab_agent.claude")
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)


def api_key() -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if key:
        return key
    value = load_secrets().get("ANTHROPIC_API_KEY")
    return str(value) if value else None


@lru_cache(maxsize=1)
def _lab():
    root = str(LAB_AGENT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from agent.service import LabAgentService
    from config.settings import load_settings
    return LabAgentService(load_settings(CONFIG))


NAS_ROOT = Path(os.getenv("APP_NAS_ROOT", r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes"))


def _local_execution() -> bool:
    """execution.backend in settings.yaml: "local" runs run_python on the host (NAS readable,
    see lab-agent/execution/local_backend.py); anything else uses the Docker container."""
    return str((_lab().settings.raw.get("execution") or {}).get("backend", "docker")) == "local"


@lru_cache(maxsize=1)
def _sandbox():
    """The run_python backend and the path of each source inside it.

    local: real paths, the NAS included (the behavior Feather through the app's local mirror,
    same content, faster). docker: the sources Docker can mount; NAS shares cannot be
    bind-mounted without credentials."""
    lab = _lab()
    if lab.sandbox is None:
        return None, {}
    mounts: dict[str, Path] = {}
    for source in lab.data_sources.sources.values():
        path = source.path
        mirror = ROOT / ".cache" / source.name / path.name
        if mirror.is_file():
            path = mirror
        if not _local_execution() and (str(path).startswith("\\\\") or not path.exists()):
            continue
        mounts[source.name] = path
    if _local_execution():
        from execution import LocalSandbox, default_protected_dirs
        mounts["nas"] = NAS_ROOT
        return LocalSandbox(default_protected_dirs(ROOT)), mounts
    from execution import DockerSandbox
    return DockerSandbox(tuple(mounts.values()), image=lab.settings.execution_image), mounts


def _sandbox_path(index: int, name: str) -> str:
    """Where run_python finds a source: its real path (local) or its container mount."""
    if _local_execution():
        return str(_sandbox()[1][name])
    return f"/mnt/data/{index}"


def _bounded(value: object, limit: int = TOOL_RESULT_LIMIT) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[TRUNCATED: refine the query, select fewer columns or aggregate first.]"


def _result(value: object, error: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {"content": [{"type": "text", "text": _bounded(value)}]}
    if error:
        payload["is_error"] = True
    return payload


def _clean_figure(figure: Any) -> dict[str, Any] | None:
    if isinstance(figure, str):
        try:
            figure = json.loads(figure)
        except ValueError:
            return None
    if not isinstance(figure, dict) or not isinstance(figure.get("data"), list):
        return None
    return {"data": figure["data"], "layout": figure.get("layout") or {}}


def _build_tools(emit):
    """In-process MCP tools; `emit` pushes UI events (figures) to the browser stream."""
    from claude_agent_sdk import tool

    lab = _lab()

    async def call(fn, *args):
        try:
            return _result(await asyncio.to_thread(fn, *args))
        except Exception as exc:  # tool errors go back to the model, never raw to the page
            return _result({"error": str(exc)[:800]}, error=True)

    @tool("search_code", "Full-text search over the indexed lab repositories (code, docs, configs). Leave repository empty to search all of them. Returns repository:path citations and snippets.",
          {"type": "object", "properties": {"query": {"type": "string"}, "repository": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 30}}, "required": ["query"]})
    async def search_code(args):
        lab.sync()
        return await call(lambda: [
            {"citation": r.citation, "repository": r.repository, "path": r.path, "snippet": r.snippet}
            for r in lab.index.search(args["query"], limit=int(args.get("limit") or 10), repository=args.get("repository") or None)
        ])

    @tool("list_repository_files", "List the files of one configured repository (sensitive files are never listed).",
          {"type": "object", "properties": {"repository": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 2000}}, "required": ["repository"]})
    async def list_repository_files(args):
        return await call(lab.connector.list_files, args["repository"], int(args.get("limit") or 300))

    @tool("read_repository_file", "Read a line range (max 500 lines per call) of a file in a configured repository.",
          {"type": "object", "properties": {"repository": {"type": "string"}, "path": {"type": "string"}, "start_line": {"type": "integer", "minimum": 1}, "end_line": {"type": "integer", "minimum": 1}}, "required": ["repository", "path"]})
    async def read_repository_file(args):
        start = int(args.get("start_line") or 1)
        end = int(args.get("end_line") or start + 299)
        return await call(lab.connector.read_text, args["repository"], args["path"], start, end)

    @tool("git_status", "Show uncommitted and untracked changes of a configured repository.",
          {"type": "object", "properties": {"repository": {"type": "string"}}, "required": ["repository"]})
    async def git_status(args):
        return await call(lab.connector.git_status, args["repository"])

    @tool("list_sources", "List the configured read-only lab data sources (behavior Feather, behavior_metrics SQLite, ephys and ephys_results directories, openfield, Alyx, and the whole NAS share for run_python) and the path of each in run_python.",
          {"type": "object", "properties": {}})
    async def list_sources(args):
        def run():
            paths = {name: _sandbox_path(index, name) for index, name in enumerate(_sandbox()[1])}
            note = "not available in run_python (network share or API): use query_database / query_data"
            items = [{**item, "sandbox_path": paths.get(item.get("name")) or note} for item in lab.data.sources()]
            if "nas" in paths:
                items.append({"name": "nas", "kind": "network share (run_python only)", "read_only": True,
                              "sandbox_path": paths["nas"],
                              "note": "Whole team NAS share: data/ (VFT_data raw sessions, CSV_data, database), coregistration_db/, ephys/. Browse it level by level with os.scandir; never walk it recursively from the top."})
            return items
        return await call(run)

    @tool("describe_source", "Describe a source: tables, columns, endpoints or files (resource = table or relative file path). For ephys, also returns the local recording inventory.",
          {"type": "object", "properties": {"source": {"type": "string"}, "resource": {"type": "string"}}, "required": ["source"]})
    async def describe_source(args):
        def run():
            description = lab.data.describe(args["source"], args.get("resource") or "")
            description.update(lab.scientific_guide.source(args["source"]))
            return description
        return await call(run)

    @tool("search_data_catalog", "Search the scientific data catalog: definitions, keys, units, joins and caveats (behavior, behavior_metrics, openfield, ephys, alyx).",
          {"type": "object", "properties": {"query": {"type": "string"}, "source": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["query"]})
    async def search_data_catalog(args):
        return await call(lab.scientific_guide.search, args["query"], args.get("source") or "", int(args.get("limit") or 6))

    @tool("query_data", "Read bounded rows from an Alyx endpoint, SQLite table, Feather/CSV/Parquet file. filters = exact-equality JSON object.",
          {"type": "object", "properties": {"source": {"type": "string"}, "resource": {"type": "string"}, "filters": {"type": "object"}, "columns": {"type": "array", "items": {"type": "string"}}, "limit": {"type": "integer", "minimum": 1, "maximum": 2000}}, "required": ["source"]})
    async def query_data(args):
        return await call(lab.data.query, args["source"], args.get("resource") or "", args.get("filters") or {}, args.get("columns"), int(args.get("limit") or 100))

    @tool("query_database", "Run one read-only SQL SELECT (CTEs allowed, DuckDB dialect for files) over a SQLite source or Feather/CSV/TSV/Parquet files. For files the table is called `data`; a glob resource such as **/alf/probe*/clusters.metrics.csv combines files with a source_file column. Name the columns (SELECT * is blocked).",
          {"type": "object", "properties": {"source": {"type": "string"}, "sql": {"type": "string"}, "resource": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 5000}}, "required": ["source", "sql"]})
    async def query_database(args):
        return await call(lab.data.query_sql, args["source"], args["sql"], args.get("resource") or "", int(args.get("limit") or 500))

    @tool("aggregate_data", "count/mean/sum/min/max of a field, optionally grouped, on a read-only source (Alyx coverage may be incomplete).",
          {"type": "object", "properties": {"source": {"type": "string"}, "resource": {"type": "string"}, "field": {"type": "string"}, "operation": {"type": "string", "enum": ["count", "mean", "sum", "min", "max"]}, "filters": {"type": "object"}, "group_by": {"type": "string"}}, "required": ["source", "resource", "field"]})
    async def aggregate_data(args):
        return await call(lab.data.aggregate, args["source"], args["resource"], args["field"], args.get("operation") or "mean", args.get("filters") or {}, args.get("group_by") or "")

    @tool("show_figure", "Display a Plotly figure to the user in the chat. `figure` is a Plotly JSON object {data: [...traces], layout: {...}}. Use for small data; for large data print the figure from run_python instead.",
          {"type": "object", "properties": {"figure": {"type": "object"}, "caption": {"type": "string"}}, "required": ["figure"]})
    async def show_figure(args):
        figure = _clean_figure(args.get("figure"))
        if figure is None:
            return _result({"error": "figure must be an object with a `data` list"}, error=True)
        emit({"type": "figure", "figure": figure, "caption": args.get("caption") or ""})
        return _result("Figure displayed to the user.")

    tools = [search_code, list_repository_files, read_repository_file, git_status, list_sources,
             describe_source, search_data_catalog, query_data, query_database, aggregate_data, show_figure]

    sandbox, mounts = _sandbox()
    if sandbox is not None:
        from execution import ExecutionRequest

        if _local_execution():
            where = ("Run Python on the lab server (timeout up to 600 s) with pandas, NumPy, PyArrow, SciPy, scikit-learn, DuckDB, zarr. "
                     "It reads every source at the sandbox_path given by list_sources (Windows paths: use raw strings r\"\\\\...\") "
                     "and the whole NAS share `nas` (raw VFT sessions, CSV_data, ephys spikes.times.npy, spikepack, histology). "
                     "Everything outside the run's working folder is read-only: writing, deleting, subprocesses and network are blocked. "
                     "The NAS is slow: list folders level by level and load only the files and columns needed.")
        else:
            where = ("Run Python 3.12 in an isolated Docker container (no network, read-only data, 2 CPU, 4 GB, timeout up to 600 s) "
                     "with pandas, NumPy, PyArrow, SciPy, scikit-learn. Data sources are mounted read-only at the sandbox_path given by list_sources.")

        @tool("run_python", where + " Print compact results. To show a figure, print one line `PLOTLY_FIGURE:` followed by the Plotly JSON ({\"data\": [...], \"layout\": {...}}) built with json.dumps; it is displayed to the user and removed from the output you receive.",
              {"type": "object", "properties": {"code": {"type": "string"}, "timeout_seconds": {"type": "integer", "minimum": 5, "maximum": 600}}, "required": ["code"]})
        async def run_python(args):
            def run():
                result = sandbox.execute(ExecutionRequest(
                    code=args["code"],
                    input_mounts=tuple(mounts.values()),
                    timeout_seconds=int(args.get("timeout_seconds") or 120),
                    network=False,
                ))
                kept: list[str] = []
                shown = 0
                for line in (result.stdout or "").splitlines():
                    if line.startswith(FIGURE_MARKER):
                        figure = _clean_figure(line[len(FIGURE_MARKER):].strip())
                        if figure is None:
                            kept.append("[figure line was not valid Plotly JSON]")
                            continue
                        emit({"type": "figure", "figure": figure, "caption": ""})
                        shown += 1
                        kept.append(f"[figure {shown} displayed to the user]")
                    else:
                        kept.append(line)
                return {"exit_code": result.exit_code, "stdout": "\n".join(kept)[-40_000:], "stderr": (result.stderr or "")[-8_000:]}
            try:
                payload = await asyncio.to_thread(run)
            except Exception as exc:
                return _result({"error": str(exc)[:800]}, error=True)
            # A crashing script is a failed step: the page marks it and exports skip it.
            return _result(payload, error=payload["exit_code"] != 0)

        tools.append(run_python)
    return tools


def _system_prompt() -> str:
    lab = _lab()
    repos = ", ".join(lab.connector.repository_names) or "none"
    local = _local_execution()
    mounted = ", ".join(
        f"{name} at {_sandbox_path(index, name)}" + ("" if local else f" ({'a single file' if path.is_file() else 'a directory'})")
        for index, (name, path) in enumerate(_sandbox()[1].items())
    )
    if _sandbox()[0] is None:
        sandbox = "disabled"
    elif local:
        sandbox = (f"available (run_python, on the lab server, reads the whole NAS share read-only), paths: {mounted}. "
                   "In run_python, prefer the reprocessed spike sorting in ephys_results (written since 2026-12-10) over the older one in ephys/coregistration_db")
    else:
        sandbox = f"available (run_python), mounts: {mounted}"
    return f"""You are the research assistant of the Cazettes lab (INVIBE, neuroscience), embedded in the lab dashboard.
You help researchers explore their data and code, run analyses and make figures. The lab knowledge is in CLAUDE.md and in your skills: load the relevant skill before an analysis.

Tools: only the mcp lab tools. Repositories (read-only): {repos}. Python: {sandbox}. You cannot modify files, run shell commands or access the network.

Working rules:
- Ground every claim in a tool result: cite code as `repository:path:line` and data as source/resource. Say clearly when something is uncertain or not verified.
- For data questions: search_data_catalog + describe_source first, then query_database for counts and grouping, run_python for anything derived (event arrays, per-bout metrics, statistics, fits).
- Report the analysis unit, filters, formula, and the number of sessions and mice. Sessions from one mouse are not independent animals.
- Show results as figures whenever it helps (run_python with PLOTLY_FIGURE, or show_figure). Never describe a figure you did not display.
- Answer in the user's language (French or English). Be concise: short paragraphs, Markdown tables for numbers.
"""


def _options(emit, resume: str | None):
    from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server

    tools = _build_tools(emit)
    server = create_sdk_mcp_server(name="lab", version="1.0.0", tools=tools)
    CLAUDE_HOME.mkdir(parents=True, exist_ok=True)
    skills = sorted(p.name for p in (WORKSPACE / ".claude" / "skills").iterdir() if (p / "SKILL.md").is_file())
    return ClaudeAgentOptions(
        model=MODEL,
        effort=EFFORT,
        thinking={"type": "adaptive"},
        system_prompt=_system_prompt(),
        cwd=str(WORKSPACE),
        tools=[],  # no built-in tool (no shell, no file access): only the lab tools below
        mcp_servers={"lab": server},
        allowed_tools=[f"mcp__lab__{item.name}" for item in tools],
        disallowed_tools=["Bash", "Write", "Edit", "NotebookEdit", "Read", "Grep", "Glob", "WebFetch", "WebSearch"],
        permission_mode="dontAsk",
        setting_sources=["project"],  # CLAUDE.md + skills of the workspace only
        skills=skills,
        max_turns=MAX_TURNS,
        max_budget_usd=MAX_BUDGET_USD,
        include_partial_messages=True,
        resume=resume or None,
        env={"ANTHROPIC_API_KEY": api_key() or "", "CLAUDE_CONFIG_DIR": str(CLAUDE_HOME)},
        stderr=lambda line: log.debug("claude: %s", line),
    )


def _tool_label(name: str, data: dict[str, Any]) -> str:
    short = name.removeprefix("mcp__lab__")
    detail = data.get("query") or data.get("sql") or data.get("path") or data.get("resource") or data.get("source") or data.get("repository") or ""
    if short == "run_python":
        detail = (data.get("code") or "").strip().splitlines()[0][:120] if data.get("code") else ""
    return f"{short}: {str(detail)[:160]}".rstrip(": ")


async def _run(prompt: str, resume: str | None, emit, stop: threading.Event, finished: threading.Event) -> None:
    from claude_agent_sdk import (AssistantMessage, ResultMessage, StreamEvent, SystemMessage,
                                  TextBlock, ToolResultBlock, ToolUseBlock, UserMessage, query)

    streamed_text = False
    async for message in query(prompt=prompt, options=_options(emit, resume)):
        if stop.is_set():
            break
        if isinstance(message, SystemMessage) and message.subtype == "init":
            emit({"type": "session", "session_id": message.data.get("session_id")})
        elif isinstance(message, StreamEvent):
            event = message.event
            if message.parent_tool_use_id is None and event.get("type") == "content_block_delta":
                delta = event.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    streamed_text = True
                    emit({"type": "text", "text": delta["text"]})
            elif event.get("type") == "message_start":
                streamed_text = False
        elif isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    emit({"type": "tool", "id": block.id, "label": _tool_label(block.name, block.input or {}),
                          "code": (block.input or {}).get("code") or (block.input or {}).get("sql") or ""})
                elif isinstance(block, TextBlock) and not streamed_text and block.text:
                    emit({"type": "text", "text": block.text})
            emit({"type": "break"})
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    emit({"type": "tool_done", "id": block.tool_use_id, "error": bool(block.is_error)})
        elif isinstance(message, ResultMessage):
            finished.set()
            emit({"type": "done", "session_id": message.session_id, "turns": message.num_turns,
                  "seconds": round(message.duration_ms / 1000, 1), "cost_usd": message.total_cost_usd,
                  "error": (message.result or message.subtype) if message.is_error else None})


def stream(prompt: str, session_id: str | None = None) -> Iterator[str]:
    """Server-sent events for one question; keeps the conversation through `session_id`."""
    def sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"

    if not api_key():
        yield sse({"type": "error", "message": "The assistant is not configured: add ANTHROPIC_API_KEY to .secrets/secrets.toml, then restart the app."})
        return
    if not _slots.acquire(blocking=False):
        yield sse({"type": "error", "message": "The assistant is busy with other questions. Try again in a minute."})
        return

    events: queue.Queue[dict[str, Any] | None] = queue.Queue()
    stop = threading.Event()
    finished = threading.Event()

    def worker():
        # The SDK drives the Claude CLI as a subprocess: on Windows that needs a Proactor loop,
        # whatever loop policy uvicorn installed.
        loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
        try:
            loop.run_until_complete(_run(prompt, session_id, events.put, stop, finished))
        except Exception:
            log.exception("Lab assistant run failed")
            if not finished.is_set():
                events.put({"type": "error", "message": "The assistant failed. Check the server logs for details."})
        finally:
            loop.close()
            events.put(None)
            _slots.release()

    threading.Thread(target=worker, name="lab-agent-claude", daemon=True).start()
    started = time.monotonic()
    try:
        while True:
            try:
                item = events.get(timeout=15)
            except queue.Empty:
                yield ": keep-alive\n\n"  # keeps proxies (Cloudflare) from closing a long analysis
                if time.monotonic() - started > 1800:
                    stop.set()
                    yield sse({"type": "error", "message": "The question took more than 30 minutes and was stopped."})
                    return
                continue
            if item is None:
                return
            yield sse(item)
    finally:
        stop.set()


def status() -> dict[str, Any]:
    lab = _lab()
    return {
        "configured": bool(api_key()),
        "model": MODEL,
        "repositories": list(lab.connector.repository_names),
        "sources": [source.name for source in lab.data_sources.sources.values()],
        "sandbox": _sandbox()[0] is not None,
        "sandbox_mounts": list(_sandbox()[1]),
        # For exported scripts: sandbox mount -> original lab path, runnable on a lab machine.
        "sandbox_paths": [
            {"name": name, "mount": _sandbox_path(index, name),
             "path": (lab.data_sources.sources[name].path if name in lab.data_sources.sources else path).as_posix()}
            for index, (name, path) in enumerate(_sandbox()[1].items())
        ],
    }
