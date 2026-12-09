#!/usr/bin/env python
"""Read-only inventory of scalar Alyx session values and their date ranges."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.alyx_client import DEFAULT_LAB, DEFAULT_URL, connect  # noqa: E402
from dashboard.app_config import alyx_credentials  # noqa: E402

REPORTS = ROOT / "reports" / "alyx"


def scalar_leaves(value, path="json"):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from scalar_leaves(child, f"{path}.{key}")
    elif isinstance(value, list):
        if value and all(not isinstance(item, (dict, list)) for item in value):
            yield path, json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    elif value is not None:
        yield path, value


def record_id(record):
    return record.get("id") or str(record.get("url", "")).rstrip("/").rsplit("/", 1)[-1]


def main():
    username, password = alyx_credentials()
    client = connect(DEFAULT_URL, username, password)
    summaries = client.rest("sessions", "list", no_cache=True, lab=DEFAULT_LAB)

    def read(summary):
        return client.rest("sessions", "read", id=record_id(summary), no_cache=True)

    details = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(read, summary) for summary in summaries]
        for future in as_completed(futures):
            details.append(future.result())

    values = defaultdict(lambda: defaultdict(lambda: {"count": 0, "first": None, "last": None, "examples": []}))
    records = []
    for detail in details:
        date = str(detail.get("start_time") or "")[:10] or None
        identity = {
            "session_id": record_id(detail),
            "subject": detail.get("subject"),
            "date": date,
            "protocol": detail.get("task_protocol"),
        }
        metadata = (detail.get("json") or {}).get("virtual_foraging") or {}
        records.append({
            **identity,
            "task_protocol": detail.get("task_protocol"),
            "location": detail.get("location"),
            "session_number": detail.get("number"),
            "source_protocol": metadata.get("source_protocol"),
            "training_type": metadata.get("training_type"),
            "recording_type": metadata.get("recording_type", metadata.get("rec_type")),
            "rig_number": metadata.get("rig_number"),
            "session_probabilities": metadata.get("session_probabilities"),
            "reward_probability": metadata.get("reward_probability"),
            "switch_probability": metadata.get("switch_probability"),
            "site_color": metadata.get("site_color"),
            "session_version": metadata.get("session_version", metadata.get("version")),
            "tube_cooperation": metadata.get("tube_cooperation", metadata.get("tube")),
            "headfix_cooperation": metadata.get("headfix_cooperation", metadata.get("headfix")),
            "treadmill_comfort": metadata.get("treadmill_comfort", metadata.get("comfort_on_treadmill")),
        })
        leaves = [
            ("session.task_protocol", detail.get("task_protocol")),
            ("session.type", detail.get("type")),
            ("session.location", detail.get("location")),
            ("session.number", detail.get("number")),
        ]
        leaves.extend(scalar_leaves(detail.get("json") or {}))
        for path, raw_value in leaves:
            if raw_value is None or raw_value == "":
                continue
            value = json.dumps(raw_value, ensure_ascii=False, sort_keys=True, default=str) if isinstance(raw_value, (dict, list)) else str(raw_value)
            entry = values[path][value]
            entry["count"] += 1
            if date:
                entry["first"] = min(entry["first"], date) if entry["first"] else date
                entry["last"] = max(entry["last"], date) if entry["last"] else date
            if len(entry["examples"]) < 3:
                entry["examples"].append(identity)

    report = {
        "lab": DEFAULT_LAB,
        "session_count": len(details),
        "first_session": min((str(row.get("start_time") or "")[:10] for row in details if row.get("start_time")), default=None),
        "last_session": max((str(row.get("start_time") or "")[:10] for row in details if row.get("start_time")), default=None),
        "fields": {
            path: dict(sorted(entries.items(), key=lambda item: (-item[1]["count"], item[0].lower())))
            for path, entries in sorted(values.items())
        },
        "records": sorted(records, key=lambda row: (row["date"] or "", row["subject"] or "", row["session_id"] or "")),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    destination = REPORTS / "alyx_value_inventory.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_destination = REPORTS / "alyx_session_inventory.csv"
    with csv_destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else [])
        writer.writeheader()
        writer.writerows(report["records"])
    print(f"sessions={report['session_count']} fields={len(report['fields'])} output={destination} csv={csv_destination}")


if __name__ == "__main__":
    main()
