from __future__ import annotations

from pathlib import Path
from typing import Iterable
import os
import re

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .base import ReadOnlyDataConnector


class AlyxConnector(ReadOnlyDataConnector):
    """Read-only Alyx REST connector using the dashboard's ONE-api conventions."""

    def __init__(self, base_url: str | None = None, lab: str | None = None):
        self.base_url = (base_url or os.getenv("ALYX_URL", "https://cazettes.iblcore.org")).rstrip("/")
        self.lab = lab or os.getenv("ALYX_LAB", "cazetteslab")
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        username, password = self._credentials()
        if not username or not password:
            raise RuntimeError("Alyx credentials are missing (set ALYX_USERNAME and ALYX_PASSWORD).")
        # Reuse the exact connection path used by the working dashboard:
        # authentication plus Alyx schema refresh (needed for dynamic endpoints).
        try:
            from dashboard.alyx_client import connect
            client = connect(self.base_url, username.strip(), password)
        except ImportError:
            from one.webclient import AlyxClient
            client = AlyxClient(base_url=self.base_url, silent=True)
            client.authenticate(username=username.strip(), password=password, cache_token=False, force=True)
        self._client = client
        return client

    @staticmethod
    def _credentials() -> tuple[str, str]:
        username = os.getenv("ALYX_USERNAME", "").strip()
        password = os.getenv("ALYX_PASSWORD", "")
        if username and password:
            return username, password
        config_dir = os.getenv("APP_CONFIG_DIR") or Path(__file__).resolve().parents[2] / ".secrets"
        secret_path = Path(config_dir) / "secrets.toml"
        try:
            with secret_path.open("rb") as handle:
                config = tomllib.load(handle).get("alyx", {})
            return str(config.get("username", "")).strip(), str(config.get("password", ""))
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            return "", ""

    def healthcheck(self) -> dict[str, object]:
        return {"implemented": True, "read_only": True, "base_url": self.base_url, "lab": self.lab}

    def describe_schema(self) -> dict[str, object]:
        """Return the discovered read-only Alyx endpoint names and filter hints."""
        client = self._get_client()
        schemes = getattr(client, "rest_schemes", None)
        endpoints = sorted(getattr(schemes, "endpoints", ()) or ())
        return {"base_url": self.base_url, "lab": self.lab, "endpoints": endpoints}

    def list_sessions(self, subject: str | None = None, limit: int = 50) -> list[dict]:
        client = self._get_client()
        filters = {}
        if subject:
            filters["subject"] = subject
        rows = client.rest("sessions", "list", no_cache=True, **filters)
        return rows[: max(1, min(limit, 200))]

    def list_weighings(self, subject: str | None = None, limit: int = 200) -> list[dict]:
        """Return read-only mouse weighing records from Alyx."""
        client = self._get_client()
        if hasattr(client, "rest_schemes") and "weighings" not in client.rest_schemes.endpoints:
            raise RuntimeError("Alyx schema does not expose the read-only 'weighings' endpoint")
        filters = {}
        if subject:
            filters["subject"] = subject
        try:
            rows = client.rest("weighings", "list", no_cache=True, **filters)
        except Exception:
            if subject:
                filters.pop("subject", None)
                filters["nickname"] = subject
                rows = client.rest("weighings", "list", no_cache=True, **filters)
            else:
                raise
        return rows[: max(1, min(limit, 1000))]

    def query(self, resource: str, filters: dict | None = None, limit: int = 200) -> list[dict]:
        """Generic read-only Alyx resource query; never permits write endpoints."""
        resource = str(resource or "").strip().strip("/")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", resource) or resource in {"login", "auth", "token"}:
            raise ValueError("Invalid or forbidden Alyx resource")
        # Do not inject ``lab`` globally: Alyx resources expose different
        # filter fields. The caller/agent must provide only supported filters.
        query = dict(filters or {})
        rows = self._get_client().rest(resource, "list", no_cache=True, **query)
        return rows[: max(1, min(int(limit), 1000))]

    def iter_resources(self) -> Iterable[Path]:
        return iter(())
