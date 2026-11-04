"""Small local authentication gate for the Streamlit dashboard."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

import streamlit as st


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


def logout() -> None:
    for key in ("authenticated_user", "auth_failures", "auth_error"):
        st.session_state.pop(key, None)


def require_authentication() -> AuthenticatedUser:
    """Stop the current Streamlit run until local credentials are verified."""
    # Used only by the separate localhost-only development launcher. Never set
    # this variable on the public Streamlit service.
    if os.getenv("APP_AUTH_BYPASS") == "1" or _is_local_dev_request():
        return AuthenticatedUser("local-dev", "admin")

    current = st.session_state.get("authenticated_user")
    if isinstance(current, dict) and current.get("username") and current.get("role"):
        return AuthenticatedUser(current["username"], current["role"])

    st.html(
        """
        <style>
        .st-key-login_shell {
            width: min(420px, calc(100vw - 32px));
            max-width: 420px;
            margin: 12vh auto 0 auto;
        }
        .st-key-login_shell [data-testid="stForm"] {
            width: 100%;
        }
        </style>
        """
    )
    with st.container(key="login_shell"):
        st.markdown("## Connexion")
        if not USERS_FILE.is_file():
            st.error("Aucun compte n'est configuré. Exécutez `python scripts/manage-users.py`. ")
            st.stop()

        failures = int(st.session_state.get("auth_failures", 0))
        if failures >= 5:
            st.error("Trop de tentatives incorrectes. Fermez cet onglet et réessayez plus tard.")
            st.stop()

        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Utilisateur", autocomplete="username")
            password = st.text_input(
                "Mot de passe", type="password", autocomplete="current-password"
            )
            submitted = st.form_submit_button("Se connecter", type="primary", width="stretch")
        if st.session_state.pop("auth_error", False):
            st.error("Identifiants incorrects.")
        if submitted:
            user = verify_credentials(username, password)
            if user is None:
                st.session_state["auth_failures"] = failures + 1
                st.session_state["auth_error"] = True
            else:
                st.session_state["authenticated_user"] = {
                    "username": user.username,
                    "role": user.role,
                }
                st.session_state["auth_failures"] = 0
            st.rerun()
    st.stop()


def _is_local_dev_request() -> bool:
    """Recognize only the dedicated local development port, never the public app."""
    try:
        if int(st.get_option("server.port")) == 8512:
            return True
    except Exception:
        pass
    try:
        host = str(st.context.headers.get("Host", "")).lower()
    except Exception:
        return False
    return host in {"127.0.0.1:8512", "localhost:8512", "[::1]:8512"}


def render_account_sidebar(user: AuthenticatedUser) -> None:
    st.caption(f"Connecté : **{user.username}** · {user.role}")
    if st.button("Se déconnecter", key="auth_logout", width="stretch"):
        logout()
        st.rerun()

