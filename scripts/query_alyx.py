#!/usr/bin/env python
"""Small read-only Alyx interrogation tool.

Examples (PowerShell):
    python scripts/query_alyx.py protocols
    python scripts/query_alyx.py sessions --subject VF090 --limit 20
    python scripts/query_alyx.py list --endpoint subjects --limit 10

Credentials are read from ALYX_USERNAME / ALYX_PASSWORD when available;
otherwise the script prompts without echoing the password.
"""

from __future__ import annotations

import argparse
from collections import Counter
import getpass
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.alyx_client import DEFAULT_LAB, DEFAULT_URL, connect  # noqa: E402


def _client(args):
    username = args.username or os.getenv("ALYX_USERNAME")
    if not username:
        username = input("Alyx username: ").strip()
    password = args.password or os.getenv("ALYX_PASSWORD")
    if not password:
        password = getpass.getpass("Alyx password: ")
    return connect(args.url, username, password)


def _sessions(client, lab: str, subject: str | None = None):
    filters = {"lab": lab}
    if subject:
        filters["subject"] = subject
    return client.rest("sessions", "list", no_cache=True, **filters)


def protocols(client, lab: str, subject: str | None):
    rows = _sessions(client, lab, subject)
    protocols = Counter((row.get("task_protocol") or "<empty>") for row in rows)
    types = Counter((row.get("type") or "<empty>") for row in rows)
    print(f"Sessions: {len(rows)}")
    print("\nTask protocols:")
    for value, count in sorted(protocols.items(), key=lambda item: str(item[0]).lower()):
        print(f"  {value}: {count}")
    print("\nSession types:")
    for value, count in sorted(types.items(), key=lambda item: str(item[0]).lower()):
        print(f"  {value}: {count}")


def list_endpoint(client, args):
    filters = json.loads(args.filters) if args.filters else {}
    if args.lab and "lab" not in filters:
        filters["lab"] = args.lab
    if args.subject and args.endpoint == "sessions" and "subject" not in filters:
        filters["subject"] = args.subject
    rows = client.rest(args.endpoint, "list", no_cache=True, **filters)
    if args.limit is not None:
        rows = rows[: args.limit]
    print(json.dumps(rows, ensure_ascii=False, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(description="Read-only Alyx query helper")
    parser.add_argument("command", choices=["protocols", "sessions", "list"])
    parser.add_argument("--url", default=os.getenv("ALYX_URL", DEFAULT_URL))
    parser.add_argument("--lab", default=os.getenv("ALYX_LAB", DEFAULT_LAB))
    parser.add_argument("--username")
    parser.add_argument("--password", help="Avoid on shared shell history; prefer ALYX_PASSWORD")
    parser.add_argument("--subject", help="Mouse ID, for protocols/sessions")
    parser.add_argument("--endpoint", default="sessions", help="Alyx endpoint for list")
    parser.add_argument("--filters", help='JSON filters, e.g. ''{"subject":"VF090"}''')
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    client = _client(args)
    if args.command == "protocols":
        protocols(client, args.lab, args.subject)
    elif args.command == "sessions":
        args.endpoint = "sessions"
        list_endpoint(client, args)
    else:
        list_endpoint(client, args)


if __name__ == "__main__":
    main()
