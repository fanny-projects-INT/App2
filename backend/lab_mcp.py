"""The lab assistant's tools as an MCP server, for Claude Code and the Claude app (2026-12-17).

Served by the app at /mcp (streamable HTTP, stateless). Same tools as the assistant page
(backend/claude_agent.py), with the same read-only guardrails, except:
- show_figure is left out: MCP clients cannot display Plotly figures;
- run_python returns figures as PNG images (`PNG_FIGURE:` + base64 on one line).

Access: `Authorization: Bearer <token>`, either a personal token for Claude Code
(backend/mcp_tokens.py) or an OAuth access token for the Claude app (backend/lab_oauth.py). Every call is
written to logs/mcp-audit.log with the user. The Claude reasoning runs on each user's own
Claude account; only the tools run on this machine.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
from functools import lru_cache
import json
import logging
from pathlib import Path
import time
from typing import Any

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from backend import claude_agent
from backend.lab_oauth import SCOPE, LabOAuthProvider
from backend.mcp_tokens import TokenStore

PNG_MARKER = "PNG_FIGURE:"
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 3_000_000
LEFT_OUT = {"show_figure", "run_python"}  # run_python is redefined below for images

_user: contextvars.ContextVar[str] = contextvars.ContextVar("lab_mcp_user", default="?")
audit = logging.getLogger("lab_agent.mcp_audit")


def _audit_log() -> None:
    if audit.handlers:
        return
    folder = Path(__file__).resolve().parents[1] / "logs"
    folder.mkdir(exist_ok=True)
    handler = logging.FileHandler(folder / "mcp-audit.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    audit.addHandler(handler)
    audit.setLevel(logging.INFO)
    audit.propagate = False


RUN_PYTHON_DESCRIPTION = (
    "Run Python on the lab server (timeout up to 600 s, 8 GB memory, runs may queue when the server is busy) "
    "with pandas, NumPy, PyArrow, SciPy, scikit-learn, DuckDB, zarr, matplotlib. "
    "It reads every source at the sandbox_path given by list_sources (Windows paths: use raw strings r\"\\\\...\") "
    "and the whole team NAS share `nas` (raw VFT sessions, CSV_data, ephys spikes.times.npy, spikepack, histology). "
    "Everything outside the run's working folder is read-only: writing, deleting, subprocesses and network are blocked. "
    "The NAS is slow: list folders level by level and load only the files and columns needed. Print compact results. "
    "To return a figure, draw it with matplotlib and print one line: "
    "import io, base64; buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=110, bbox_inches='tight'); "
    f"print('{PNG_MARKER}' + base64.b64encode(buf.getvalue()).decode()). "
    f"Up to {MAX_IMAGES} figures per run; they come back as images and are removed from the text output."
)


def _instructions() -> str:
    knowledge = (claude_agent.WORKSPACE / "CLAUDE.md").read_text(encoding="utf-8")
    knowledge = "\n".join(line for line in knowledge.splitlines() if not line.startswith("Edit this file"))
    return (
        "Tools of the Cazettes lab (INVIBE): read-only access to the lab code repositories and data "
        "(behavior, ephys, NAS), and Python on the lab server. Start data questions with list_sources and "
        "search_data_catalog; cite code as repository:path:line. Never claim a result you did not compute.\n\n"
        + knowledge
    )


def _images(stdout: str) -> tuple[str, list[types.ImageContent]]:
    kept: list[str] = []
    images: list[types.ImageContent] = []
    for line in (stdout or "").splitlines():
        if line.startswith(PNG_MARKER):
            data = line[len(PNG_MARKER):].strip()
            try:
                raw = base64.b64decode(data, validate=True)
            except ValueError:
                kept.append("[figure line was not valid base64]")
                continue
            if not raw.startswith(b"\x89PNG") or len(raw) > MAX_IMAGE_BYTES or len(images) >= MAX_IMAGES:
                kept.append("[figure skipped: not a PNG, larger than 3 MB, or more than 4 figures]")
                continue
            images.append(types.ImageContent(type="image", data=data, mime_type="image/png"))
            kept.append(f"[figure {len(images)} returned as an image]")
        elif line.startswith(claude_agent.FIGURE_MARKER):
            kept.append("[Plotly figure ignored here: return a matplotlib PNG with PNG_FIGURE instead]")
        else:
            kept.append(line)
    return "\n".join(kept), images


async def _run_python(args: dict[str, Any]) -> types.CallToolResult:
    from execution import ExecutionRequest

    sandbox, mounts = claude_agent._sandbox()
    request = ExecutionRequest(code=args["code"], input_mounts=tuple(mounts.values()),
                               timeout_seconds=int(args.get("timeout_seconds") or 120), network=False)
    try:
        result = await asyncio.to_thread(sandbox.execute, request)
    except Exception as exc:
        return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps({"error": str(exc)[:800]}))], is_error=True)
    text, images = _images(result.stdout)
    payload = {"exit_code": result.exit_code, "stdout": text[-40_000:], "stderr": (result.stderr or "")[-8_000:]}
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False)), *images],
        is_error=result.exit_code != 0,
    )


@lru_cache(maxsize=1)
def _catalog() -> tuple[dict[str, Any], list[types.Tool]]:
    """SDK tools of the assistant page (handlers + schemas), built once."""
    handlers: dict[str, Any] = {}
    tools: list[types.Tool] = []
    read_only = types.ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
    for item in claude_agent._build_tools(lambda event: None):
        if item.name in LEFT_OUT:
            continue
        handlers[item.name] = item.handler
        tools.append(types.Tool(name=item.name, description=item.description, input_schema=item.input_schema,
                                annotations=read_only))
    if claude_agent._sandbox()[0] is not None:
        tools.append(types.Tool(
            name="run_python", description=RUN_PYTHON_DESCRIPTION, annotations=read_only,
            input_schema={"type": "object", "properties": {"code": {"type": "string"},
                          "timeout_seconds": {"type": "integer", "minimum": 5, "maximum": 600}}, "required": ["code"]},
        ))
    return handlers, tools


async def _list_tools(ctx, params) -> types.ListToolsResult:
    return types.ListToolsResult(tools=(await asyncio.to_thread(_catalog))[1])


async def _call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    name, args = params.name, dict(params.arguments or {})
    started = time.monotonic()
    handlers, tools = await asyncio.to_thread(_catalog)
    if name == "run_python" and any(t.name == "run_python" for t in tools):
        result = await _run_python(args)
    elif name in handlers:
        raw = await handlers[name](args)
        result = types.CallToolResult(
            content=[types.TextContent(type="text", text=block.get("text", "")) for block in raw.get("content", [])],
            is_error=bool(raw.get("is_error")),
        )
    else:
        result = types.CallToolResult(content=[types.TextContent(type="text", text=f"Unknown tool: {name}")], is_error=True)
    detail = claude_agent._tool_label(name, args).removeprefix(name).lstrip(": ")
    audit.info("user=%s tool=%s ok=%s seconds=%.1f %s", _user.get(), name, not result.is_error,
               time.monotonic() - started, detail[:200].replace("\n", " "))
    return result


class LabMcpEndpoint:
    """ASGI app for /mcp: checks the bearer token, then hands the request to the MCP transport."""

    def __init__(self, tokens: TokenStore | None = None, oauth: LabOAuthProvider | None = None):
        self.tokens = tokens or TokenStore()
        self.oauth = oauth or LabOAuthProvider()
        server = Server("cazettes-lab", version="1.0.0", title="Cazettes lab",
                        instructions=_instructions(), on_list_tools=_list_tools, on_call_tool=_call_tool)
        self.manager = StreamableHTTPSessionManager(app=server, stateless=True, json_response=True)
        _audit_log()

    def run(self):
        return self.manager.run()

    @property
    def resource_url(self) -> str:
        return f"{self.oauth.public_url}/mcp"

    def oauth_routes(self) -> list:
        """OAuth discovery, /authorize, /token, /register, /revoke (mcp.server.auth)."""
        from mcp.server.auth.routes import create_auth_routes, create_protected_resource_routes
        from mcp.server.auth.settings import ClientRegistrationOptions, RevocationOptions
        from pydantic import AnyHttpUrl
        from starlette.routing import Route

        public = AnyHttpUrl(self.oauth.public_url)
        routes = create_auth_routes(
            self.oauth, issuer_url=public,
            client_registration_options=ClientRegistrationOptions(enabled=True, valid_scopes=[SCOPE], default_scopes=[SCOPE]),
            revocation_options=RevocationOptions(enabled=True),
        )
        resource = create_protected_resource_routes(
            resource_url=AnyHttpUrl(self.resource_url), authorization_servers=[public],
            scopes_supported=[SCOPE], resource_name="Cazettes lab",
        )
        # Some clients ask for the metadata without the resource path.
        alias = Route("/.well-known/oauth-protected-resource", endpoint=resource[0].endpoint, methods=["GET", "OPTIONS"])
        return [*routes, *resource, alias]

    def _user(self, token: str) -> str | None:
        if token.startswith("clab_"):
            return self.tokens.verify(token)
        access = self.oauth.verify_access(token)
        return access.subject if access else None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        header = dict(scope.get("headers") or {}).get(b"authorization", b"").decode("latin-1")
        token = header[7:].strip() if header[:7].lower() == "bearer " else ""
        username = await asyncio.to_thread(self._user, token) if token else None
        if username is None:
            body = b'{"error":"invalid_token","detail":"Sign in with your lab account, or create a personal token on the Agent page of the lab app."}'
            metadata = f'{self.oauth.public_url}/.well-known/oauth-protected-resource/mcp'
            challenge = f'Bearer error="invalid_token", resource_metadata="{metadata}"'.encode()
            await send({"type": "http.response.start", "status": 401, "headers": [
                (b"content-type", b"application/json"), (b"www-authenticate", challenge)]})
            await send({"type": "http.response.body", "body": body})
            return
        reset = _user.set(username)
        try:
            await self.manager.handle_request(scope, receive, send)
        finally:
            _user.reset(reset)

