"""OAuth 2.1 for the lab MCP server, so the Claude app can connect with the lab app accounts (2026-12-17).

The Claude app (claude.ai, desktop Chat, mobile) adds custom connectors through OAuth only:
1. it discovers /.well-known/oauth-protected-resource/mcp and /.well-known/oauth-authorization-server;
2. registers itself at /register (dynamic client registration);
3. sends the user to /authorize (PKCE), which redirects to /oauth/login: the user types their
   lab app username and password and allows access;
4. exchanges the code at /token for an access token (1 h) and a refresh token (30 days, rotated).

The protocol endpoints come from the MCP library (mcp.server.auth); this module stores clients
and tokens and renders the login page. Only SHA-256 hashes of tokens are stored, in
.secrets/mcp_oauth.json. Redirects are allowed only to Claude (claude.ai, claude.com) and to
localhost (Claude Code). A token stops working when its app account is removed or disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import html
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Callable
from urllib.parse import urlparse

from mcp.server.auth.provider import (AccessToken, AuthorizationCode, AuthorizationParams, AuthorizeError,
                                      RefreshToken, RegistrationError, TokenError, construct_redirect_uri)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from dashboard.app_config import USERS_FILE
from dashboard.auth import load_users

ROOT = Path(__file__).resolve().parents[1]
OAUTH_FILE = ROOT / ".secrets" / "mcp_oauth.json"
PUBLIC_URL = os.getenv("APP_PUBLIC_URL", "https://cazettes-lab.com").rstrip("/")
ACCESS_SECONDS = 3600
REFRESH_SECONDS = 30 * 24 * 3600
CODE_SECONDS = 300
LOGIN_SECONDS = 900
MAX_CLIENTS = 500
SCOPE = "lab"
CLAUDE_CALLBACKS = {"https://claude.ai/api/mcp/auth_callback", "https://claude.com/api/mcp/auth_callback"}
EXTRA_CALLBACKS = {u.strip() for u in os.getenv("APP_OAUTH_EXTRA_REDIRECTS", "").split(",") if u.strip()}


def allowed_redirect(uri: str) -> bool:
    """Claude's OAuth callbacks, or a local callback (Claude Code listens on localhost)."""
    if uri in CLAUDE_CALLBACKS or uri in EXTRA_CALLBACKS:
        return True
    parsed = urlparse(uri)
    return parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"}


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass
class _Pending:
    client: OAuthClientInformationFull
    params: AuthorizationParams
    expires_at: float


class LabOAuthProvider:
    """Storage of the OAuth server (implements mcp's OAuthAuthorizationServerProvider)."""

    def __init__(self, path: Path = OAUTH_FILE, users_file: Path = USERS_FILE, public_url: str = PUBLIC_URL):
        self.path = path
        self.users_file = users_file
        self.public_url = public_url.rstrip("/")
        self._lock = threading.Lock()
        self._pending: dict[str, _Pending] = {}
        self._codes: dict[str, AuthorizationCode] = {}

    # -- storage
    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        for key in ("clients", "access", "refresh"):
            data.setdefault(key, {})
        return data

    def _save(self, data: dict) -> None:
        now = time.time()
        for key in ("access", "refresh"):
            data[key] = {k: v for k, v in data[key].items() if v["expires_at"] > now}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        temp.replace(self.path)

    def _active(self, username: str) -> bool:
        account = load_users(self.users_file).get(username)
        return bool(account) and not account.get("disabled", False)

    # -- clients
    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        with self._lock:
            raw = self._load()["clients"].get(client_id)
        return OAuthClientInformationFull.model_validate(raw) if raw else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        uris = [str(u) for u in client_info.redirect_uris or []]
        if not uris or not all(allowed_redirect(u) for u in uris):
            raise RegistrationError("invalid_redirect_uri", "Only Claude and localhost callbacks are accepted.")
        with self._lock:
            data = self._load()
            if len(data["clients"]) >= MAX_CLIENTS:
                raise RegistrationError("invalid_client_metadata", "Too many registered clients.")
            data["clients"][client_info.client_id] = client_info.model_dump(mode="json", exclude_none=True)
            self._save(data)

    # -- authorization
    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        if not allowed_redirect(str(params.redirect_uri)):
            raise AuthorizeError("invalid_request", "This redirect address is not allowed.")
        request_id = secrets.token_urlsafe(24)
        now = time.time()
        with self._lock:
            self._pending = {k: v for k, v in self._pending.items() if v.expires_at > now}
            self._pending[request_id] = _Pending(client, params, now + LOGIN_SECONDS)
        return f"{self.public_url}/oauth/login?request={request_id}"

    def pending(self, request_id: str) -> _Pending | None:
        with self._lock:
            item = self._pending.get(request_id)
        return item if item and item.expires_at > time.time() else None

    def finish(self, request_id: str, username: str | None) -> str:
        """Redirect URL back to the client: with a code if username is set, else access_denied."""
        with self._lock:
            item = self._pending.pop(request_id, None)
        if item is None or item.expires_at <= time.time():
            raise ValueError("This sign-in request has expired. Start again from Claude.")
        params = item.params
        if username is None:
            return construct_redirect_uri(str(params.redirect_uri), error="access_denied", state=params.state)
        code = secrets.token_urlsafe(32)
        with self._lock:
            self._codes[code] = AuthorizationCode(
                code=code, scopes=params.scopes or [SCOPE], expires_at=time.time() + CODE_SECONDS,
                client_id=item.client.client_id, code_challenge=params.code_challenge,
                redirect_uri=params.redirect_uri, redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
                resource=params.resource, subject=username,
            )
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state)

    async def load_authorization_code(self, client: OAuthClientInformationFull, authorization_code: str) -> AuthorizationCode | None:
        with self._lock:
            code = self._codes.get(authorization_code)
        if code is None or code.client_id != client.client_id or code.expires_at <= time.time():
            return None
        return code

    def _issue(self, data: dict, client_id: str, username: str, scopes: list[str], resource: str | None) -> OAuthToken:
        access, refresh = secrets.token_urlsafe(32), secrets.token_urlsafe(40)
        now = time.time()
        common = {"client_id": client_id, "subject": username, "scopes": scopes, "resource": resource}
        data["access"][_digest(access)] = {**common, "expires_at": int(now + ACCESS_SECONDS)}
        data["refresh"][_digest(refresh)] = {**common, "expires_at": int(now + REFRESH_SECONDS)}
        self._save(data)
        return OAuthToken(access_token=access, token_type="Bearer", expires_in=ACCESS_SECONDS,
                          scope=" ".join(scopes), refresh_token=refresh)

    async def exchange_authorization_code(self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode) -> OAuthToken:
        with self._lock:
            if self._codes.pop(authorization_code.code, None) is None:
                raise TokenError("invalid_grant", "Authorization code already used.")
            return self._issue(self._load(), client.client_id, authorization_code.subject or "",
                               authorization_code.scopes, authorization_code.resource)

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        with self._lock:
            raw = self._load()["refresh"].get(_digest(refresh_token))
        if not raw or raw["client_id"] != client.client_id or raw["expires_at"] <= time.time():
            return None
        if not self._active(raw["subject"]):
            return None
        return RefreshToken(token=refresh_token, client_id=raw["client_id"], scopes=raw["scopes"],
                            expires_at=raw["expires_at"], resource=raw.get("resource"), subject=raw["subject"])

    async def exchange_refresh_token(self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]) -> OAuthToken:
        with self._lock:
            data = self._load()
            if data["refresh"].pop(_digest(refresh_token.token), None) is None:
                raise TokenError("invalid_grant", "Refresh token already used.")
            return self._issue(data, client.client_id, refresh_token.subject or "",
                               scopes or refresh_token.scopes, refresh_token.resource)

    async def load_access_token(self, token: str) -> AccessToken | None:
        return self.verify_access(token)

    def verify_access(self, token: str) -> AccessToken | None:
        with self._lock:
            raw = self._load()["access"].get(_digest(token))
        if not raw or raw["expires_at"] <= time.time() or not self._active(raw["subject"]):
            return None
        return AccessToken(token=token, client_id=raw["client_id"], scopes=raw["scopes"],
                           expires_at=raw["expires_at"], resource=raw.get("resource"), subject=raw["subject"])

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        with self._lock:
            data = self._load()
            key = _digest(token.token)
            data["access"].pop(key, None)
            data["refresh"].pop(key, None)
            self._save(data)

    # -- per-user management (Agent page)
    def connections(self, username: str) -> list[dict]:
        """The user's connected OAuth clients (one row per client with a live refresh token)."""
        with self._lock:
            data = self._load()
        rows: dict[str, dict] = {}
        for raw in data["refresh"].values():
            if raw["subject"] != username:
                continue
            client = data["clients"].get(raw["client_id"], {})
            row = rows.setdefault(raw["client_id"], {"id": raw["client_id"], "name": client.get("client_name") or "Claude",
                                                     "expires": raw["expires_at"]})
            row["expires"] = max(row["expires"], raw["expires_at"])
        return list(rows.values())

    def disconnect(self, username: str, client_id: str) -> bool:
        with self._lock:
            data = self._load()
            removed = 0
            for key in ("access", "refresh"):
                before = len(data[key])
                data[key] = {k: v for k, v in data[key].items() if not (v["subject"] == username and v["client_id"] == client_id)}
                removed += before - len(data[key])
            if removed:
                self._save(data)
        return bool(removed)


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cazettes lab · Connect {client}</title><style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#f6f7f9;font:15px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:#16202b}}
main{{width:min(400px,92vw);padding:28px 28px 24px;border:1px solid #e4e7eb;border-radius:14px;background:#fff;box-shadow:0 8px 30px rgba(22,32,43,.06)}}
h1{{margin:0 0 6px;font-size:19px;font-weight:600}}p{{margin:0 0 16px;color:#4a5663;font-size:14px}}
ul{{margin:0 0 18px;padding-left:18px;color:#4a5663;font-size:13.5px}}label{{display:block;margin:0 0 4px;font-size:13px;color:#4a5663}}
input{{box-sizing:border-box;width:100%;height:38px;margin:0 0 12px;padding:0 10px;border:1px solid #d3d9df;border-radius:8px;font:inherit}}
.row{{display:flex;flex-direction:row-reverse;gap:8px;margin-top:6px}}button{{flex:1;height:38px;border:1px solid #d3d9df;border-radius:8px;background:#fff;font:inherit;cursor:pointer}}
button.go{{border-color:#1f5f8b;background:#1f5f8b;color:#fff}}.err{{margin:0 0 12px;color:#b4434f}}small{{display:block;margin-top:14px;color:#7b8691;font-size:12px}}
</style></head><body><main>
<h1>Connect {client} to the Cazettes lab</h1>
<p><strong>{client}</strong> asks to use the lab tools with your lab account:</p>
<ul><li>read the lab code repositories and data, including the NAS;</li><li>run read-only Python on the lab server.</li></ul>
{error}<form method="post" action="/oauth/login" autocomplete="on">
<input type="hidden" name="request" value="{request}">
<label for="u">Lab app username</label><input id="u" name="username" autocomplete="username" required value="{username}">
<label for="p">Password</label><input id="p" name="password" type="password" autocomplete="current-password" required>
<div class="row"><button class="go" type="submit" name="action" value="allow">Allow</button><button type="submit" name="action" value="deny" formnovalidate>Cancel</button></div>
</form><small>You will return to {host}. Disconnect it any time on the Agent page of the lab app.</small>
</main></body></html>"""

_HEADERS = {"Cache-Control": "no-store", "X-Frame-Options": "DENY", "Content-Security-Policy": "frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer"}


def _page(item: _Pending, request_id: str, error: str = "", username: str = "", status: int = 200) -> HTMLResponse:
    client = html.escape(item.client.client_name or "Claude")
    host = html.escape(urlparse(str(item.params.redirect_uri)).netloc or "the application")
    body = _PAGE.format(client=client, request=html.escape(request_id), username=html.escape(username), host=host,
                        error=f'<p class="err">{html.escape(error)}</p>' if error else "")
    return HTMLResponse(body, status_code=status, headers=_HEADERS)


def login_endpoints(provider: LabOAuthProvider, authenticate: Callable[[str, str, str], str]):
    """GET/POST /oauth/login. `authenticate(username, password, client_ip)` returns the username
    or raises ValueError with a message for the user (wrong password, too many attempts)."""

    async def login(request: Request) -> Response:
        if request.method == "GET":
            request_id = request.query_params.get("request", "")
            item = provider.pending(request_id)
            if item is None:
                return HTMLResponse("<p>This sign-in request has expired. Start again from Claude.</p>", 400, headers=_HEADERS)
            return _page(item, request_id)
        form = await request.form()
        request_id = str(form.get("request", ""))
        item = provider.pending(request_id)
        if item is None:
            return HTMLResponse("<p>This sign-in request has expired. Start again from Claude.</p>", 400, headers=_HEADERS)
        # Only an explicit Cancel denies: Enter submits the form with the default (first) button, Allow, and a
        # form posted without any button value is a sign-in attempt too.
        if form.get("action") == "deny":
            return RedirectResponse(provider.finish(request_id, None), status_code=302, headers=_HEADERS)
        username = str(form.get("username", ""))
        try:
            user = authenticate(username, str(form.get("password", "")), request.client.host if request.client else "unknown")
        except ValueError as error:
            return _page(item, request_id, str(error), username, status=401)
        return RedirectResponse(provider.finish(request_id, user), status_code=302, headers=_HEADERS)

    return login
