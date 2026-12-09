"""Small local authentication gate for the Streamlit dashboard."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from pathlib import Path



AUTH_VERSION = 1
PBKDF2_ITERATIONS = 600_000
USERS_FILE = Path(__file__).resolve().parents[1] / ".streamlit" / "users.json"
_DUMMY_SALT = bytes.fromhex("a15fc104457bc8212efbfcc6319b76da")
_DUMMY_HASH = hashlib.pbkdf2_hmac(
    "sha256", b"invalid-password", _DUMMY_SALT, PBKDF2_ITERATIONS
).hex()


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    role: str


def _normalized_username(username: str) -> str:
    return username.strip().casefold()


def password_record(password: str, *, salt: bytes | None = None) -> dict[str, object]:
    if len(password) < 12:
        raise ValueError("Le mot de passe doit contenir au moins 12 caractères.")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return {
        "salt": salt.hex(),
        "password_hash": digest.hex(),
        "iterations": PBKDF2_ITERATIONS,
    }


def load_users(path: Path = USERS_FILE) -> dict[str, dict[str, object]]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != AUTH_VERSION or not isinstance(payload.get("users"), dict):
        raise ValueError("Format du fichier utilisateurs invalide.")
    return payload["users"]


def verify_credentials(
    username: str, password: str, path: Path = USERS_FILE
) -> AuthenticatedUser | None:
    normalized = _normalized_username(username)
    record = load_users(path).get(normalized)
    if record and not record.get("disabled", False):
        salt = bytes.fromhex(str(record["salt"]))
        expected = str(record["password_hash"])
        iterations = int(record.get("iterations", PBKDF2_ITERATIONS))
    else:
        salt, expected, iterations = _DUMMY_SALT, _DUMMY_HASH, PBKDF2_ITERATIONS
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()
    valid = hmac.compare_digest(actual, expected)
    if not valid or record is None or record.get("disabled", False):
        return None
    return AuthenticatedUser(normalized, str(record.get("role", "user")))


def save_user(
    username: str,
    password: str,
    role: str = "user",
    path: Path = USERS_FILE,
) -> None:
    normalized = _normalized_username(username)
    if not normalized or any(character.isspace() for character in normalized):
        raise ValueError("Le nom d'utilisateur ne doit pas être vide ni contenir d'espaces.")
    if role not in {"admin", "user"}:
        raise ValueError("Le rôle doit être 'admin' ou 'user'.")
    users = load_users(path)
    users[normalized] = {
        **password_record(password),
        "role": role,
        "disabled": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"version": AUTH_VERSION, "users": users}, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
