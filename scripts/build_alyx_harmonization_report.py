#!/usr/bin/env python
"""Build a session-level Alyx harmonization plan from the read-only audit CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "alyx"
SOURCE = REPORTS / "alyx_session_inventory.csv"
DESTINATION = REPORTS / "alyx_harmonization_corrections.csv"

TASK_PROTOCOLS = {
    "VF-1": "1stTraining",
    "VF-2": "2ndTraining",
    "VF-T": "Task",
}
TRAINING_PROTOCOLS = {
    "1": "1stTraining",
    "2": "2ndTraining",
    "3": "Task",
    "4": "Task",
}
RECORDING_TYPES = {"VF-1": "0", "VF-2": "0", "VF-T": "0", "NP-H": "1", "NP-R": "2"}


def normalized_training(value):
    match = re.search(r"[1-4]", str(value or ""))
    return TRAINING_PROTOCOLS.get(match.group(0)) if match else None


def probability_payload(value):
    pairs = re.findall(r"(\d+)\s*/\s*(\d+)", value)
    payload = {}
    if pairs:
        payload["reward_probability"] = int(pairs[0][0]) / 100
        payload["switch_probability"] = int(pairs[0][1]) / 100
    if len(pairs) > 1:
        payload["blocks"] = {
            "reward_probabilities": [str(int(pair[0]) / 100) for pair in pairs],
            "switch_probabilities": [str(int(pair[1]) / 100) for pair in pairs],
        }
    color = re.search(r"\b(blue|yellow)\b", value, flags=re.I)
    if color:
        payload["site_color"] = color.group(1).lower()
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def add(rows, source, field, current, canonical, confidence, reason):
    rows.append({
        "session_id": source["session_id"],
        "date": source["date"],
        "subject": source["subject"],
        "field": field,
        "current_value": current,
        "canonical_value": canonical,
        "confidence": confidence,
        "reason": reason,
    })


def main():
    with SOURCE.open(newline="", encoding="utf-8-sig") as stream:
        sessions = list(csv.DictReader(stream))

    corrections = []
    for session in sessions:
        protocol = session["task_protocol"]
        canonical_protocol = TASK_PROTOCOLS.get(protocol)
        confidence = "high"
        reason = "Legacy training label"
        if protocol in {"NP-H", "NP-R"}:
            canonical_protocol = normalized_training(session["training_type"])
            if canonical_protocol is None:
                canonical_protocol = "Task"
                confidence = "inferred"
                reason = "Recording code used as protocol; training_type is missing (Task inferred from neighboring NP sessions)"
            elif protocol == "NP-R" and session["training_type"].startswith("4"):
                canonical_protocol = "Flexiflipping"
                reason = "Recording code used as protocol; training type 4 is Flexiflipping"
            else:
                reason = "Recording code used as protocol; base task recovered from training_type"
        if canonical_protocol:
            add(corrections, session, "task_protocol", protocol, canonical_protocol, confidence, reason)

        expected_recording = RECORDING_TYPES.get(protocol)
        if expected_recording is not None and session["recording_type"] != expected_recording:
            add(
                corrections,
                session,
                "json.virtual_foraging.recording_type",
                session["recording_type"],
                expected_recording,
                "high",
                "Normalize missing/decimal legacy values to the current integer code",
            )

        location = session["location"]
        if re.fullmatch(r"rig\d+", location or "", flags=re.I) and session["rig_number"] != location.lower():
            add(
                corrections,
                session,
                "json.virtual_foraging.rig_number",
                session["rig_number"],
                location.lower(),
                "high",
                "Use the stable Alyx session.location spelling",
            )

        probability = session["session_probabilities"]
        if probability:
            add(
                corrections,
                session,
                "json.virtual_foraging.session_probabilities",
                probability,
                probability_payload(probability),
                "high",
                "Split the legacy combined value into current probability/color fields, then retire the combined field",
            )

        if session["training_type"] == "2 !!":
            add(corrections, session, "json.virtual_foraging.training_type", "2 !!", "2", "high", "Remove migration annotation")
        if session["tube_cooperation"] == "1 +":
            add(corrections, session, "json.virtual_foraging.tube_cooperation", "1 +", "MANUAL_REVIEW", "manual", "Does not map safely to high/middle/low")
        if session["treadmill_comfort"] == "0/1 ?":
            add(corrections, session, "json.virtual_foraging.treadmill_comfort", "0/1 ?", "MANUAL_REVIEW", "manual", "Does not map safely to high/low")

    corrections.sort(key=lambda row: (row["field"], row["date"], row["subject"], row["session_id"]))
    with DESTINATION.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(corrections[0]))
        writer.writeheader()
        writer.writerows(corrections)
    print(f"corrections={len(corrections)} output={DESTINATION}")


if __name__ == "__main__":
    main()
