"""Personal access tokens for the lab MCP server (2026-12-17).

Each app user creates their own tokens from the Assistant page and pastes one into Claude Code.
Only a SHA-256 of each token is stored, in .secrets/mcp_tokens.json (git-ignored, unreadable by
the agent's Python). A token stops working when it is revoked or when its app account is
removed or disabled.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import threading
import time

from dashboard.app_config import USERS_FILE
from dashboard.auth import load_users

ROOT = Path(__file__).resolve().parents[1]
TOKENS_FILE = ROOT / ".secrets" / "mcp_tokens.json"
PREFIX = "clab_"
MAX_TOKENS_PER_USER = 5
_LAST_USED_EVERY = 600  # seconds between two writes of "last_used" for one token


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class TokenStore:
    def __init__(self, path: Path = TOKENS_FILE, users_file: Path = USERS_FILE):
        self.path = path
        self.users_file = users_file
        self._lock = threading.Lock()
        self._touched: dict[str, float] = {}

    def _load(self) -> dict[str, dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _save(self, records: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(records, indent=2), encoding="utf-8")
        temp.replace(self.path)

    def create(self, username: str, label: str = "") -> dict:
        token = PREFIX + secrets.token_urlsafe(32)
        with self._lock:
            records = self._load()
            if sum(1 for r in records.values() if r["user"] == username) >= MAX_TOKENS_PER_USER:
                raise ValueError(f"At most {MAX_TOKENS_PER_USER} tokens per person: revoke an old one first.")
            record = {"id": secrets.token_hex(4), "user": username, "label": label.strip()[:60],
                      "created": _now(), "last_used": None}
            records[_digest(token)] = record
            self._save(records)
        return {**record, "token": token}

    def list(self, username: str) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._load().values() if r["user"] == username]

    def revoke(self, username: str, token_id: str) -> bool:
        with self._lock:
            records = self._load()
            keys = [k for k, r in records.items() if r["user"] == username and r["id"] == token_id]
            for key in keys:
                del records[key]
            if keys:
                self._save(records)
            return bool(keys)

    def verify(self, token: str) -> str | None:
        """The username of a valid token, or None."""
        if not token.startswith(PREFIX):
            return None
        key = _digest(token)
        with self._lock:
            records = self._load()
            record = records.get(key)
            if record is None:
                return None
            username = record["user"]
            if username != "local-dev":
                account = load_users(self.users_file).get(username)
                if not account or account.get("disabled", False):
                    return None
            now = time.monotonic()
            if now - self._touched.get(key, -_LAST_USED_EVERY) >= _LAST_USED_EVERY:
                self._touched[key] = now
                record["last_used"] = _now()
                self._save(records)
        return username
