"""Read-only inspection of the configured Alyx account and API capabilities."""

from __future__ import annotations

from pathlib import Path
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.alyx_client import DEFAULT_URL, connect  # noqa: E402


def main():
    secrets = tomllib.loads((ROOT / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))
    username = secrets["alyx"]["username"]
    client = connect(DEFAULT_URL, username, secrets["alyx"]["password"])
    user = client.rest("users", "read", id=username, no_cache=True)
    safe_fields = [
        "username", "email", "first_name", "last_name", "is_active", "is_staff",
        "is_superuser", "groups", "lab", "labs", "roles",
    ]
    print("Authenticated account:")
    for field in safe_fields:
        if field in user:
            print(f"  {field}: {user[field]}")

    schema = client.get("/api/schema", clobber=True, expires=True)
    paths = schema.get("paths", {}) if isinstance(schema, dict) else {}
    session_methods = {}
    for path, definition in paths.items():
        if "session" not in str(path).lower() or not isinstance(definition, dict):
            continue
        methods = sorted(key.upper() for key in definition if key.lower() in {"get", "post", "put", "patch", "delete"})
        if methods:
            session_methods[path] = methods
    print("\nSession endpoints and HTTP methods declared by schema:")
    for path, methods in sorted(session_methods.items()):
        print(f"  {path}: {', '.join(methods)}")

    permission_paths = [path for path in paths if "permission" in str(path).lower()]
    print("\nPermission-related endpoints exposed by schema:")
    print(f"  {permission_paths or 'none'}")


if __name__ == "__main__":
    main()
