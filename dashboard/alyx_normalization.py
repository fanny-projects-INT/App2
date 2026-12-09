"""Flatten Alyx sessions into the user-facing VFT session table."""

from __future__ import annotations

from datetime import datetime
from math import isfinite
import re


NORMALIZE_VERSION = 5


COLUMNS = [
    "mouse_id",
    "date",
    "protocol",
    "task_protocol",
    "session_time",
    "experimentalist",
    "recording_type",
    "recording_type_code",
    "training_type",
    "session_probabilities",
    "block_probabilities",
    "reward_probability",
    "switch_probability",
    "site_color",
    "vr_type",
    "corridor_gradient_enabled",
    "blocks",
    "version",
    "correct_bouts",
    "valid_bouts",
    "total_bouts",
    "manual_reward_ul",
    "reward_ul",
    "total_reward_ul",
    "licks",
    "rewarded_licks",
    "unrewarded_licks",
    "session_duration_min",
    "reward_rate_per_min",
    "poops_number",
    "tube",
    "headfix",
    "comfort_on_treadmill",
    "bout_rate_per_min",
    "session_comments",
    "rig_number",
    "rig_number_canonical",
    "session_id",
]

TRAINING_TYPES = {
    "1": "1st training",
    "1.0": "1st training",
    "2": "2nd training",
    "2.0": "2nd training",
    "3": "Task",
    "3.0": "Task",
    "4": "Task flexiflipping",
    "4.0": "Task flexiflipping",
    "1sttraining": "1st training",
    "2ndtraining": "2nd training",
    "task": "Task",
    "task_flexiflipping": "Task flexiflipping",
}

RECORDING_TYPES = {
    "0": "None",
    "0.0": "None",
    "1": "Neuropixel habituation",
    "1.0": "Neuropixel habituation",
    "2": "Neuropixel",
    "2.0": "Neuropixel",
    "3": "Optogenetics",
    "3.0": "Optogenetics",
}

PROTOCOL_DISPLAY = {
    "vf1": "1st training",
    "1sttraining": "1st training",
    "vf2": "2nd training",
    "2ndtraining": "2nd training",
    "vft": "Task",
    "task": "Task",
    "nph": "NPH",
    "npr": "NPR",
}

TASK_PROTOCOLS = {
    "vf1": "1stTraining", "1sttraining": "1stTraining",
    "vf2": "2ndTraining", "2ndtraining": "2ndTraining",
    "vft": "Task", "task": "Task", "nph": "Task",
    "npr": "Flexiflipping", "taskflexiflipping": "Flexiflipping",
    "spontaneoustask": "spontaneous_task",
    "oft": "OFT", "sit": "SIT", "sdt": "SDT",
}


def _protocol_display(value):
    rendered = str(value or "Unspecified").strip()
    key = re.sub(r"[^a-z0-9]+", "", rendered.lower())
    return PROTOCOL_DISPLAY.get(key, rendered)


def _task_protocol(value):
    rendered = str(value or "Unspecified").strip()
    key = re.sub(r"[^a-z0-9]+", "", rendered.lower())
    return TASK_PROTOCOLS.get(key, rendered)


def _recording_code(value):
    try:
        code = int(float(value))
    except (TypeError, ValueError):
        return 0
    return code if code in {0, 1, 2} else 0


def _rig_canonical(value):
    rendered = str(value or "").strip().lower()
    match = re.search(r"(?:rig\s*)?([123])$", rendered)
    return f"rig{match.group(1)}" if match else None


def _dict(value):
    return value if isinstance(value, dict) else {}


def _first(*values):
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) else None


def _datetime(value):
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _metadata(payload):
    payload = _dict(payload)
    return _dict(payload.get("virtual_foraging"))


def _probabilities(payload, metadata):
    direct = _first(
        metadata.get("session_probabilities"),
        metadata.get("probas"),
        payload.get("session_probabilities"),
        payload.get("probas"),
        payload.get("Probas"),
    )
    reward = _first(metadata.get("reward_probability"), metadata.get("reward_proba"))
    switch = _first(metadata.get("switch_probability"), metadata.get("switch_proba"))

    def percentage(value):
        parsed = _number(value)
        if parsed is None:
            return None
        parsed = parsed * 100 if abs(parsed) <= 1 else parsed
        return str(int(round(parsed))) if float(parsed).is_integer() else f"{parsed:.1f}".rstrip("0").rstrip(".")

    direct_text = str(direct).strip() if direct is not None else ""
    if "/" in direct_text:
        normalized = re.sub(r"\s*[;,]\s*", " · ", direct_text)
        normalized = re.sub(r"\s*[-,]\s*(blue|yellow)\s*$", r" · \1", normalized, flags=re.I)
        return re.sub(r"\b(blue|yellow)\b", lambda match: match.group(1).title(), normalized)
    reward_value = percentage(_first(reward, direct))
    switch_value = percentage(switch)
    if reward_value is not None and switch_value is not None:
        return f"{reward_value}/{switch_value}"
    return _block_probabilities(payload, metadata)


def _block_probabilities(payload, metadata):
    blocks = _dict(metadata.get("blocks"))
    rewards = blocks.get("reward_probabilities")
    switches = blocks.get("switch_probabilities")
    if rewards and switches:
        def percentage(value):
            parsed = _number(value)
            if parsed is None:
                return "—"
            parsed = parsed * 100 if abs(parsed) <= 1 else parsed
            return str(int(round(parsed))) if float(parsed).is_integer() else f"{parsed:.1f}".rstrip("0").rstrip(".")
        pairs = [f"{percentage(reward)}/{percentage(switch)}" for reward, switch in zip(rewards, switches)]
        return " · ".join(pairs)
    return None


def _probability_fields(payload, metadata):
    reward = _first(metadata.get("reward_probability"), metadata.get("reward_proba"), payload.get("reward_probability"), payload.get("reward_proba"))
    switch = _first(metadata.get("switch_probability"), metadata.get("switch_proba"), payload.get("switch_probability"), payload.get("switch_proba"))
    site_color = _first(metadata.get("site_color"), metadata.get("site_colour"), payload.get("site_color"), payload.get("site_colour"))
    return reward, switch, site_color


def _poop_count(actions):
    total = 0.0
    found = False
    for action in actions if isinstance(actions, list) else []:
        payload = _dict(action.get("json"))
        value = _number(_first(payload.get("count"), payload.get("poop_number")))
        if value is None:
            narrative = str(action.get("narrative") or "")
            match = re.search(r"(?i)(\d+(?:\.\d+)?)\s+poop", narrative)
            value = _number(match.group(1)) if match else None
        if value is not None:
            total += value
            found = True
    return total if found else None


def session_to_row(raw: dict) -> dict:
    payload = _dict(raw.get("session_json"))
    metadata = _metadata(payload)
    trials = _dict(payload.get("trials"))
    water = _dict(payload.get("water_administration"))
    start = _datetime(raw.get("start_time"))
    end = _datetime(raw.get("end_time"))
    elapsed_duration = None
    if start and end:
        elapsed_duration = (end - start).total_seconds() / 60
        if elapsed_duration < 0:
            elapsed_duration = None
    # The task duration recorded by VFT is the scientific session duration.
    # Alyx start/end timestamps may include setup time or a delayed manual close,
    # so use their elapsed interval only when no task duration was saved.
    duration = _number(_first(
        metadata.get("duration_minutes"),
        metadata.get("session_duration_minutes"),
        payload.get("duration_minutes"),
        payload.get("session_duration_minutes"),
    ))
    if duration is None:
        duration_seconds = _number(_first(
            metadata.get("duration_seconds"),
            metadata.get("session_duration_seconds"),
            payload.get("duration_seconds"),
            payload.get("session_duration_seconds"),
        ))
        if duration_seconds is not None:
            duration = duration_seconds / 60
    total_bouts = _number(_first(raw.get("n_trials"), trials.get("total")))
    valid_bouts = _number(trials.get("valid"))
    correct_bouts = _number(_first(raw.get("n_correct_trials"), trials.get("correct")))
    bout_rate = _number(_first(payload.get("bout_rate"), metadata.get("bout_rate")))
    # Current Alyx VFT records store the scientific duration indirectly through
    # total bouts and bout_rate. This reconstructs the acquisition duration while
    # remaining entirely Alyx-based.
    if duration is None and total_bouts is not None and bout_rate is not None and bout_rate > 0:
        duration = total_bouts / bout_rate
    if duration is None:
        duration = _number(elapsed_duration)
    if bout_rate is None and total_bouts is not None and duration and duration > 0:
        bout_rate = total_bouts / duration

    protocol = _first(raw.get("protocol"), raw.get("session_type"), "Unspecified")
    task_protocol = _task_protocol(protocol)
    training_raw = metadata.get("training_type")
    training_type = _first(
        TRAINING_TYPES.get(str(training_raw).lower()), training_raw,
        TRAINING_TYPES.get(str(protocol).lower()),
    )
    recording_type_raw = _first(metadata.get("recording_type"), metadata.get("rec_type"))
    recording_type_code = _recording_code(recording_type_raw)
    recording_type = RECORDING_TYPES.get(str(recording_type_code), "None")
    reward_probability, switch_probability, site_color = _probability_fields(payload, metadata)
    blocks = _dict(metadata.get("blocks"))

    rig = _first(metadata.get("rig_number"), raw.get("location"), payload.get("rig_number"))
    rig_canonical = _rig_canonical(rig)
    experimenters = raw.get("experimentalists") or []
    if isinstance(experimenters, str):
        experimenters = [experimenters]

    lick_data = _dict(_first(payload.get("licks"), metadata.get("licks")))
    rewarded_licks = _number(_first(
        payload.get("rewarded_licks"), payload.get("rewardedLicks"),
        metadata.get("rewarded_licks"), metadata.get("rewardedLicks"),
        lick_data.get("rewarded"), lick_data.get("rewarded_licks"),
    ))
    unrewarded_licks = _number(_first(
        payload.get("unrewarded_licks"), payload.get("non_rewarded_licks"),
        payload.get("nonRewardedLicks"), metadata.get("unrewarded_licks"),
        metadata.get("non_rewarded_licks"), metadata.get("nonRewardedLicks"),
        lick_data.get("unrewarded"), lick_data.get("non_rewarded"),
    ))

    row = {
        "mouse_id": raw.get("mouse_id"),
        "date": start.date().isoformat() if start else None,
        "protocol": _protocol_display(protocol),
        "task_protocol": task_protocol,
        "session_time": start.time().replace(microsecond=0).isoformat() if start else None,
        "experimentalist": ", ".join(experimenters),
        "recording_type": recording_type,
        "recording_type_code": recording_type_code,
        "training_type": training_type,
        "session_probabilities": _probabilities(payload, metadata),
        "block_probabilities": _block_probabilities(payload, metadata),
        "reward_probability": reward_probability,
        "switch_probability": switch_probability,
        "site_color": site_color,
        "vr_type": metadata.get("vr_type"),
        "corridor_gradient_enabled": metadata.get("corridor_gradient_enabled"),
        "blocks": blocks or None,
        "version": _first(metadata.get("version"), raw.get("session_number")),
        "correct_bouts": correct_bouts,
        "valid_bouts": valid_bouts,
        "total_bouts": total_bouts,
        "manual_reward_ul": _number(water.get("manual")),
        "reward_ul": _number(water.get("reward")),
        "total_reward_ul": _number(water.get("total")),
        "licks": _number(_first(payload.get("licks"), payload.get("total_licks"), metadata.get("licks"))),
        "rewarded_licks": rewarded_licks,
        "unrewarded_licks": unrewarded_licks,
        "session_duration_min": duration,
        "reward_rate_per_min": _number(_first(payload.get("reward_rate"), metadata.get("reward_rate"))),
        "poops_number": _first(metadata.get("poop_number"), payload.get("poop_number"), _poop_count(raw.get("poop_actions"))),
        "tube": _first(metadata.get("tube_cooperation"), metadata.get("tube"), payload.get("tube_cooperation"), payload.get("tube")),
        "headfix": _first(metadata.get("headfix_cooperation"), metadata.get("headfix"), payload.get("headfix_cooperation"), payload.get("headfix")),
        "comfort_on_treadmill": _first(
            metadata.get("treadmill_comfort"), metadata.get("comfort_on_treadmill"), metadata.get("confort_on_treadmill"),
            payload.get("treadmill_comfort"), payload.get("comfort_on_treadmill"), payload.get("confort_on_treadmill"),
        ),
        "bout_rate_per_min": bout_rate,
        "session_comments": raw.get("narrative") or "",
        "rig_number": rig_canonical or rig,
        "rig_number_canonical": rig_canonical,
        "session_id": raw.get("session_id"),
    }
    return {column: row.get(column) for column in COLUMNS}


def normalize_sessions(raw_sessions: list[dict]) -> list[dict]:
    return [session_to_row(session) for session in raw_sessions]

