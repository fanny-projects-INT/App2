"""Local, Git-ignored configuration: API keys, the Alyx server account and dashboard accounts.

Everything lives in ``.secrets/`` at the repository root (override with the
``APP_CONFIG_DIR`` environment variable). See ``.secrets/secrets.example.toml``.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(os.getenv("APP_CONFIG_DIR", str(ROOT / ".secrets")))
SECRETS_FILE = CONFIG_DIR / "secrets.toml"
USERS_FILE = CONFIG_DIR / "users.json"


def load_secrets() -> dict:
    """Contents of the secrets file, or an empty dict when it is missing or invalid."""
    try:
        return tomllib.loads(SECRETS_FILE.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def alyx_credentials() -> tuple[str, str]:
    """Server Alyx account from the ``[alyx]`` section, or empty strings."""
    config = load_secrets().get("alyx", {})
    return str(config.get("username", "")).strip(), str(config.get("password", ""))
