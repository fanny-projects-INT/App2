"""Manually export Alyx records for the configured laboratory.

Run: python scripts/sync_alyx_to_nas.py
Credentials come from environment variables, .streamlit/secrets.toml, or a prompt.
Only successful copies replace existing files.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import gzip
import json
import os
from pathlib import Path
import sys
import tomllib
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.alyx_client import DEFAULT_LAB, DEFAULT_URL, connect  # noqa: E402

DEFAULT_DESTINATION = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\alyx")
SUBJECT_ENDPOINTS = (
    "other-actions", "water-administrations", "water-restriction",
    "surgeries", "insertions", "chronic-insertions", "weighings",
)
LAB_ENDPOINTS = ("subjects", "sessions", *SUBJECT_ENDPOINTS)


def endpoints_from_schema(schema: dict) -> dict[str, bool]:
    """Find collection GET endpoints; mark those with a detail GET endpoint."""
    paths = schema.get("paths", {})
    result = {}
    for path, methods in paths.items():
        parts = str(path).strip("/").split("/")
        if parts and parts[0] == "api":
            parts = parts[1:]
        if len(parts) != 1 or not parts[0] or "get" not in methods:
            continue
        name = parts[0]
        result[name] = any(
            "get" in detail_methods
            and str(detail_path).strip("/").split("/")[-2] == name
            and str(detail_path).strip("/").split("/")[-1].startswith("{")
            for detail_path, detail_methods in paths.items()
            if len(str(detail_path).strip("/").split("/")) >= 2
        )
    return result


def record_id(record: dict) -> str | None:
    value = record.get("id") or record.get("url")
    return str(value).rstrip("/").rsplit("/", 1)[-1] if value else None


def write_endpoint(client, name: str, read_details: bool, destination: Path,
                   lab: str, mice: list[str]) -> tuple[int, int]:
    output = destination / f"{name}.jsonl.gz"
    temporary = destination / f".{name}.{uuid4().hex}.tmp"
    try:
        filters = [{"lab": lab}] if name in {"subjects", "sessions"} else [
            {"subject": mouse} for mouse in mice
        ]
        count = 0
        summary_only = 0
        seen = set()
        with gzip.open(temporary, "wt", encoding="utf-8") as file:
            for query in filters:
                records = client.rest(name, "list", no_cache=True, **query)
                if not hasattr(records, "__iter__") or isinstance(records, (str, bytes, dict)):
                    raise TypeError(f"{name}: expected records, received {type(records).__name__}")
                for item in records:
                    if not isinstance(item, dict):
                        raise TypeError(f"{name}: unexpected record type")
                    identifier = record_id(item)
                    if identifier and identifier in seen:
                        continue
                    if identifier:
                        seen.add(identifier)
                    record = item
                    if read_details and identifier:
                        try:
                            record = client.rest(name, "read", id=identifier, no_cache=True)
                        except Exception as error:
                            if getattr(error, "errno", None) != 404:
                                raise
                            summary_only += 1
                    file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                    count += 1
        os.replace(temporary, output)
        return count, summary_only
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy Alyx REST data to the NAS")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--lab", default=DEFAULT_LAB)
    parser.add_argument("--endpoint", action="append", help="Copy only this endpoint; repeat as needed")
    args = parser.parse_args()

    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    configured = tomllib.loads(secrets_path.read_text(encoding="utf-8")).get("alyx", {}) if secrets_path.is_file() else {}
    username = os.getenv("ALYX_USERNAME") or configured.get("username") or input("Alyx username: ").strip()
    password = os.getenv("ALYX_PASSWORD") or configured.get("password") or getpass.getpass("Alyx password: ")
    client = connect(args.url, username, password)
    schema = client.get("/api/schema", clobber=True, expires=True)
    available = endpoints_from_schema(schema)
    if not available:
        # ONE has already parsed the schema; this also supports Alyx servers
        # whose OpenAPI paths use a different prefix.
        available = {name: False for name in client.rest_schemes.endpoints}
    if not available:
        raise RuntimeError("No Alyx collection endpoints found in /api/schema; export stopped")
    selected = sorted(args.endpoint or (name for name in LAB_ENDPOINTS if name in available))
    unknown = [name for name in selected if name not in available or name not in LAB_ENDPOINTS]
    if unknown:
        parser.error(f"Unknown collection endpoints: {', '.join(unknown)}")

    subjects = client.rest("subjects", "list", no_cache=True, lab=args.lab)
    mice = sorted({str(item.get("nickname") or item.get("name") or "") for item in subjects if isinstance(item, dict)} - {""})
    if not mice:
        raise RuntimeError(f"No subjects found for lab {args.lab}; export stopped")
    destination = args.destination / args.lab
    destination.mkdir(parents=True, exist_ok=True)
    counts = {}
    summaries_without_details = {}
    errors = {}
    for index, name in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {name}...", flush=True)
        try:
            counts[name], summary_only = write_endpoint(client, name, available[name], destination, args.lab, mice)
            if summary_only:
                summaries_without_details[name] = summary_only
            print(f"  {counts[name]} records ({summary_only} list records without details)", flush=True)
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
            print(f"  ERROR: {errors[name]}", file=sys.stderr, flush=True)

    manifest = {
        "source": args.url,
        "scope": "subjects and sessions filtered by lab; related records filtered by subject",
        "lab": args.lab,
        "mouse_count": len(mice),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "format": "gzip JSON Lines, one endpoint per file",
        "attempted_endpoints": selected,
        "counts": counts,
        "summaries_without_details": summaries_without_details,
        "errors": errors,
    }
    temporary_manifest = destination / f".manifest.{uuid4().hex}.tmp"
    try:
        temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary_manifest, destination / "manifest.json")
    finally:
        temporary_manifest.unlink(missing_ok=True)
    print(f"Finished: {len(counts)} endpoints copied, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
