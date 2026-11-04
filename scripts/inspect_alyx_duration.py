#!/usr/bin/env python
"""Inspect duration-like scalar fields from one Alyx session (read-only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.alyx_client import DEFAULT_LAB, DEFAULT_URL, connect  # noqa: E402


def scalar_duration_fields(value, path="json"):
    rows = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if isinstance(child, (dict, list)):
                rows.extend(scalar_duration_fields(child, child_path))
            elif any(token in str(key).lower() for token in ("dur", "start", "end", "time")):
                rows.append((child_path, child))
    elif isinstance(value, list):
        for index, child in enumerate(value[:5]):
            if isinstance(child, (dict, list)):
                rows.extend(scalar_duration_fields(child, f"{path}[{index}]"))
    return rows


def summarized(value):
    if isinstance(value, dict):
        return {str(key): summarized(child) for key, child in value.items()}
    if isinstance(value, list):
        numeric = [float(item) for item in value if isinstance(item, (int, float))]
        result = {"type": "list", "length": len(value)}
        if numeric:
            result.update(min=min(numeric), max=max(numeric))
        elif value and all(not isinstance(item, (dict, list)) for item in value):
            result["sample"] = value[:5]
        return result
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--date", required=True)
    args = parser.parse_args()
    secrets = tomllib.loads((ROOT / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))
    credentials = secrets["alyx"]
    client = connect(DEFAULT_URL, credentials["username"], credentials["password"])
    sessions = client.rest("sessions", "list", no_cache=True, lab=DEFAULT_LAB, subject=args.subject)
    matches = [row for row in sessions if str(row.get("start_time") or "").startswith(args.date)]
    print(f"matches={len(matches)}")
    for summary in matches:
        detail = client.rest("sessions", "read", id=summary.get("id"), no_cache=True)
        print("session", detail.get("id"), detail.get("task_protocol"), detail.get("start_time"), detail.get("end_time"))
        payload = detail.get("json") or {}
        print("json_keys", sorted(payload))
        print(json.dumps(summarized(payload), ensure_ascii=False, indent=2, default=str))
        for path, value in scalar_duration_fields(payload):
            print(path, "=", value)


if __name__ == "__main__":
    main()
