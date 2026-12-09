"""Read-only Alyx bridge for the Mouse data page."""

from __future__ import annotations

import json
import math
import os
import re

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _tracking_figure(context: dict, sessions: list[dict] | None = None) -> dict:
    def points(records, value_field):
        values = []
        for record in records or []:
            date = pd.to_datetime(record.get("date_time") or record.get("date"), errors="coerce")
            value = pd.to_numeric(record.get(value_field), errors="coerce")
            if pd.notna(date) and pd.notna(value):
                values.append((date, float(value)))
        return sorted(values, key=lambda item: item[0])

    def event_date(record):
        for field in ("date_time", "start_time", "date", "created_datetime", "created"):
            value = pd.to_datetime(record.get(field), errors="coerce")
            if pd.notna(value):
                return value
        return None

    water = points(context.get("water_administrations", []), "water_administered")
    weight = points(context.get("weighings", []), "weight")
    session_dates = {
        _record_id(row.get("session_id")): pd.to_datetime(row.get("date"), errors="coerce")
        for row in sessions or []
    }
    events: list[tuple[pd.Timestamp, str, str, str]] = []

    def add_events(records, label, color, description_field=""):
        for record in records or []:
            date = event_date(record)
            if date is None and record.get("session"):
                date = session_dates.get(_record_id(record.get("session")))
            if date is None or pd.isna(date):
                continue
            description = str(record.get(description_field) or record.get("name") or "").strip()
            events.append((date, label, color, description))

    add_events(context.get("surgeries"), "Surgery", "#D18432", "procedure_type")
    add_events(context.get("water_restrictions"), "Water restriction", "#328DA8", "reference_weight")
    add_events(context.get("insertions"), "Neuropixel insertion", "#C45D67", "name")
    add_events(context.get("chronic_insertions"), "Neuropixel insertion", "#C45D67", "name")
    for row in sessions or []:
        date = pd.to_datetime(row.get("date"), errors="coerce")
        if pd.notna(date):
            events.append((date, "Behavior session", "#7C3AED", str(row.get("task_protocol") or row.get("protocol") or "")))

    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=.08,
        row_heights=[.32, .32, .36],
        subplot_titles=("Weight", "Water administered", "Events"),
    )
    if water:
        figure.add_trace(go.Scatter(
            x=[item[0] for item in water], y=[item[1] for item in water],
            name="Water administered", mode="lines+markers",
            line={"color": "#328DA8", "width": 3, "shape": "spline"},
            marker={"size": 7, "color": "#328DA8"},
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f} mL<extra>Water administered</extra>",
        ), row=2, col=1)
    if weight:
        figure.add_trace(go.Scatter(
            x=[item[0] for item in weight], y=[item[1] for item in weight],
            name="Mouse weight", mode="lines+markers",
            line={"color": "#F04F47", "width": 3, "shape": "spline"},
            marker={"size": 7, "color": "#F04F47"},
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:.1f} g<extra>Mouse weight</extra>",
        ), row=1, col=1)
    for label in ("Surgery", "Water restriction", "Neuropixel insertion", "Behavior session"):
        selected = [event for event in events if event[1] == label]
        if not selected:
            continue
        figure.add_trace(go.Scatter(
            x=[event[0] for event in selected], y=[event[1] for event in selected],
            mode="markers", name=label,
            marker={"size": 9, "color": selected[0][2], "line": {"color": "#fff", "width": 1}},
            customdata=[[event[3]] for event in selected],
            hovertemplate="%{x|%d/%m/%Y}<br>%{y}<br>%{customdata[0]}<extra></extra>",
        ), row=3, col=1)
    figure.update_layout(
        height=610, margin={"l": 105, "r": 32, "t": 48, "b": 42},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest", legend={"orientation": "h", "y": 1.05, "x": 0},
    )
    figure.update_yaxes(title_text="Weight (g)", color="#F04F47", gridcolor="rgba(115,137,157,.12)", zeroline=False, row=1, col=1)
    figure.update_yaxes(title_text="Water (mL)", color="#328DA8", gridcolor="rgba(115,137,157,.12)", zeroline=False, row=2, col=1)
    figure.update_yaxes(categoryorder="array", categoryarray=["Surgery", "Water restriction", "Neuropixel insertion", "Behavior session"], gridcolor="rgba(115,137,157,.12)", row=3, col=1)
    figure.update_xaxes(showgrid=False, zeroline=False)
    if not water and not weight and not events:
        figure.add_annotation(text="No tracking data", x=.5, y=.5, xref="paper", yref="paper", showarrow=False, font={"color": "#F04F47", "size": 14})
    return json.loads(pio.to_json(figure, validate=False))


def _record_id(value) -> str:
    if isinstance(value, dict):
        value = value.get("id") or value.get("url") or value.get("name")
    return str(value or "").rstrip("/").rsplit("/", 1)[-1]


def _for_session(records, session_id):
    wanted = _record_id(session_id)
    return [record for record in records or [] if _record_id(record.get("session")) == wanted]


FULL_HISTORY_START = "2015-01-01"


class AlyxService:
    def mouse_session_metrics(self, mouse: str, session_id: str) -> dict:
        from dashboard import alyx_store as alyx
        from dashboard.alyx_normalization import session_to_row

        username, password = alyx.secret_credentials()
        if not username or not password:
            return {"available": False, "reason": "Alyx credentials are not configured."}
        try:
            client = alyx.server_info_store(username, password).client
            detail = client.rest("sessions", "read", id=session_id, no_cache=True)
            if str(detail.get("subject") or "").casefold() != mouse.casefold():
                return {"available": False, "reason": "Session does not belong to this mouse."}
            row = session_to_row({
                "session_id": detail.get("id"), "mouse_id": mouse,
                "start_time": detail.get("start_time"), "end_time": detail.get("end_time"),
                "session_number": detail.get("number"), "protocol": detail.get("task_protocol"),
                "session_type": detail.get("type"), "n_correct_trials": detail.get("n_correct_trials"),
                "n_trials": detail.get("n_trials"), "narrative": detail.get("narrative"),
                "session_json": detail.get("json") or {}, "location": detail.get("location"),
                "experimentalists": detail.get("users") or [], "poop_actions": [],
            })
            fields = (
                "session_probabilities", "recording_type_code", "session_duration_min",
                "correct_bouts", "valid_bouts", "bout_rate_per_min", "reward_rate_per_min",
                "total_reward_ul", "rig_number", "experimentalist", "version",
            )
            return {"available": True, "metrics": _clean({key: row.get(key) for key in fields})}
        except Exception as error:
            return {"available": False, "reason": f"Alyx connection failed: {error}"}

    def mouse_session_list(self, mouse: str) -> dict:
        from dashboard import alyx_store as alyx

        username, password = alyx.secret_credentials()
        if not username or not password:
            return {"available": False, "reason": "Alyx credentials are not configured."}
        try:
            client = alyx.server_info_store(username, password).client
            summaries = client.rest("sessions", "list", lab=alyx.DEFAULT_LAB, subject=mouse, no_cache=True)
            rows = []
            for session in summaries:
                protocol = str(session.get("task_protocol") or "")
                if protocol.upper() in {"OFT", "SDT", "SIT"}:
                    continue
                start = str(session.get("start_time") or "")
                rows.append({
                    "session_id": session.get("id"), "mouse_id": mouse,
                    "date": start[:10], "session_time": start,
                    "protocol": self._display_protocol(protocol), "task_protocol": protocol,
                })
            rows.sort(key=lambda row: str(row.get("session_time") or ""), reverse=True)
            return {"available": True, "sessions": rows}
        except Exception as error:
            return {"available": False, "reason": f"Alyx connection failed: {error}"}

    def mouse_session_detail(self, mouse: str, session_id: str) -> dict:
        from dashboard import alyx_store as alyx
        from dashboard.alyx_client import _poop_actions
        from dashboard.alyx_normalization import session_to_row

        username, password = alyx.secret_credentials()
        if not username or not password:
            return {"available": False, "reason": "Alyx credentials are not configured."}
        try:
            client = alyx.server_info_store(username, password).client
            detail = client.rest("sessions", "read", id=session_id, no_cache=True)
            if str(detail.get("subject") or "").casefold() != mouse.casefold():
                return {"available": False, "reason": "Session does not belong to this mouse."}
            start = detail.get("start_time")
            raw = {
                "session_id": detail.get("id"), "mouse_id": mouse,
                "start_time": start, "end_time": detail.get("end_time"),
                "session_number": detail.get("number"), "protocol": detail.get("task_protocol"),
                "session_type": detail.get("type"), "n_correct_trials": detail.get("n_correct_trials"),
                "n_trials": detail.get("n_trials"), "narrative": detail.get("narrative"),
                "session_json": detail.get("json") or {}, "location": detail.get("location"),
                "experimentalists": detail.get("users") or [],
                "poop_actions": _poop_actions(client, alyx.DEFAULT_LAB, mouse).get((mouse, str(start or "")[:10]), []),
            }
            row = session_to_row(raw)
            if str(row.get("recording_type") or "").lower().find("neuropixel") >= 0:
                row["neuropixel"] = _clean(client.rest("insertions", "list", session=session_id, no_cache=True) or [])
            return {"available": True, "session": _clean(row)}
        except Exception as error:
            return {"available": False, "reason": f"Alyx connection failed: {error}"}

    def invalidate_mouse_cache(self) -> None:
        """Drop per-mouse Alyx data so the next visit reads it again."""
        from dashboard import alyx_store as alyx

        username, password = alyx.secret_credentials()
        if not username or not password:
            return
        store = alyx.server_info_store(username, password)
        with store.lock:
            store.entries.clear()

    def lab_profiles(self) -> dict[str, dict]:
        from dashboard import alyx_store as alyx

        username, password = alyx.secret_credentials()
        if not username or not password:
            return {}
        client = alyx.server_info_store(username, password).client
        subjects = client.rest("subjects", "list", lab=alyx.DEFAULT_LAB, no_cache=True)
        profiles = {}
        for subject in subjects:
            mouse = str(subject.get("nickname") or subject.get("name") or "").strip()
            if mouse:
                sex = {"M": "Male", "F": "Female", "U": "Unknown"}.get(
                    str(subject.get("sex", "")).upper(), subject.get("sex")
                )
                profiles[mouse] = {"available": True, "profile": [
                    {"label": "SEX", "value": sex or "—"},
                    {"label": "BIRTH DATE", "value": subject.get("birth_date") or "—"},
                    {"label": "RESPONSIBLE USER", "value": subject.get("responsible_user") or "—"},
                ]}
        return profiles

    def mouse_tracking(self, mouse: str) -> dict:
        from dashboard import alyx_store as alyx

        username, password = alyx.secret_credentials()
        if not username or not password:
            return {"available": False, "reason": "Alyx credentials are not configured."}
        try:
            client = alyx.server_info_store(username, password).client
            summaries = client.rest("sessions", "list", lab=alyx.DEFAULT_LAB, subject=mouse, no_cache=True)
            rows = [
                {
                    "session_id": row.get("id"),
                    "date": str(row.get("start_time") or "")[:10],
                    "task_protocol": row.get("task_protocol"),
                    "protocol": row.get("task_protocol"),
                }
                for row in summaries
            ]
            context = alyx.load_mouse_context(client, mouse)
            return {"available": True, "tracking_figure": _tracking_figure(context, rows)}
        except Exception as error:
            return {"available": False, "reason": f"Alyx connection failed: {error}"}

    def mouse_profile(self, mouse: str) -> dict:
        from dashboard import alyx_store as alyx

        username, password = alyx.secret_credentials()
        if not username or not password:
            return {"available": False, "reason": "Alyx credentials are not configured."}
        try:
            client = alyx.server_info_store(username, password).client
            subject = client.rest("subjects", "read", id=mouse, no_cache=True)
            summaries = client.rest("sessions", "list", lab=alyx.DEFAULT_LAB, subject=mouse, no_cache=True)
        except Exception as error:
            return {"available": False, "reason": f"Alyx connection failed: {error}"}
        codes = [str(row.get("task_protocol") or "").upper() for row in summaries]
        return {
            "available": True,
            "profile": [
                {"label": "SEX", "value": {"M": "Male", "F": "Female", "U": "Unknown"}.get(str(subject.get("sex", "")).upper(), subject.get("sex")) or "—"},
                {"label": "BIRTH DATE", "value": subject.get("birth_date") or "—"},
                {"label": "RESPONSIBLE USER", "value": subject.get("responsible_user") or "—"},
            ],
            "np_recordings": sum("NPR" in code for code in codes),
            "np_habituations": sum("NPH" in code for code in codes),
        }

    def lab_category_counts(self, fresh: bool = False) -> dict[str, dict[str, int]] | None:
        from dashboard.alyx_store import load_lab_session_category_counts

        if fresh:
            from dashboard import alyx_store as alyx
            from dashboard.alyx_client import load_session_category_counts
            username, password = alyx.secret_credentials()
            if not username or not password:
                return None
            return load_session_category_counts(alyx.server_info_store(username, password).client, alyx.DEFAULT_LAB)

        return load_lab_session_category_counts()

    @staticmethod
    def _display_protocol(protocol) -> str:
        rendered = str(protocol or "").strip()
        key = re.sub(r"[^A-Z0-9]+", "", rendered.upper())
        return {
            "VF1": "1st training", "1STTRAINING": "1st training",
            "VF2": "2nd training", "2NDTRAINING": "2nd training",
            "VFT": "Task", "TASK": "Task", "NPH": "Task", "NPR": "Flexiflipping",
        }.get(key, rendered)

    @staticmethod
    def _timeline_kind(protocol, recording_type=None) -> str | None:
        key = re.sub(r"[^A-Z0-9]+", "", str(protocol or "").upper())
        recording_key = str(recording_type or "").strip()
        if recording_key in {"2", "2.0"} or key in {"NPR", "NPRECORDING"}:
            return "NP recording"
        if recording_key in {"1", "1.0"} or key in {"NPH", "NPHABITUATION"}:
            return "NP habituation"
        if key in {"OFT", "SDT", "SIT", "LDT"}:
            return "Arena"
        if key in {"VF1", "1STTRAINING"}:
            return "1st training"
        if key in {"VF2", "2NDTRAINING"}:
            return "2nd training"
        if key in {"NPR", "FLEXIFLIPPING", "FLEXIFLIPING"}:
            return "Flexiflipping"
        return "Task" if key else None

    def lab_timeline(self, fresh: bool = False) -> list[dict] | None:
        """Alyx activity feed over the lab's full history (2026-12-04, was the last 30 days).

        The Home timeline offers day / week / month views and Mouse data starts at the
        mouse's first session, so every session is needed. Detail reads are cached per session.
        """
        from dashboard.alyx_store import load_lab_session_timeline

        if fresh:
            from dashboard import alyx_store as alyx
            from dashboard.alyx_client import load_session_timeline
            username, password = alyx.secret_credentials()
            if not username or not password:
                return None
            today = pd.Timestamp.now(tz="Europe/Paris").date()
            rows = load_session_timeline(alyx.server_info_store(username, password).client,
                                         alyx.DEFAULT_LAB, FULL_HISTORY_START, today.isoformat())
        else:
            rows = load_lab_session_timeline(first_day=FULL_HISTORY_START)
        if rows is None:
            return None
        return self._format_lab_timeline(rows)

    def _format_lab_timeline(self, rows: list[dict]) -> list[dict]:
        events = []
        seen_sessions = set()
        for row in rows:
            mouse = str(row.get("mouse") or "").strip()
            protocol = row.get("protocol") or row.get("session_type")
            display_protocol = self._display_protocol(protocol)
            recording_type = str(row.get("recording_type") or "").strip()
            kind = self._timeline_kind(protocol, recording_type)
            date = pd.to_datetime(row.get("date"), errors="coerce", utc=True)
            if not mouse or mouse.upper() in {"000", "001", "VF000", "VF001"} or not kind or pd.isna(date):
                continue
            day = date.strftime("%Y-%m-%d")
            recording_label = ""
            if kind == "NP habituation":
                recording_label = "NP habituation"
            elif kind == "NP recording":
                recording_label = "NP recording"
            label = f"{display_protocol} · {recording_label}" if recording_label else display_protocol
            event = {"date": day, "mouse": mouse, "kind": kind, "label": label}
            session_key = (mouse.casefold(), date.isoformat(), event["kind"])
            if session_key in seen_sessions:
                continue
            seen_sessions.add(session_key)
            events.append(event)
        events.sort(key=lambda event: (event["date"], event["mouse"], event["kind"]))
        return events

    def mouse_data(self, mouse: str) -> dict:
        # Import lazily: Streamlit secrets and ONE are only needed for Alyx tabs.
        from dashboard import alyx_store as alyx

        username, password = alyx.secret_credentials()
        if not username or not password:
            return {"available": False, "reason": "Alyx credentials are not configured."}
        try:
            cached = alyx.server_info_store(username, password).get(
                mouse, refresh=False
            )
        except Exception as error:
            return {"available": False, "reason": f"Alyx connection failed: {error}"}
        if cached.get("rows") is None:
            return {"available": False, "reason": cached.get("rows_error") or "Alyx data unavailable."}
        subject = cached.get("subject") or {}
        rows = cached.get("rows") or []
        context = cached.get("context") or {}
        arena_protocols = {"OFT", "SDT", "SIT"}
        sessions, arena = [], []
        for row in rows:
            destination = arena if str(row.get("protocol") or "").upper() in arena_protocols else sessions
            destination.append(_clean(row))
        sessions.sort(key=lambda row: (str(row.get("date") or ""), str(row.get("session_time") or "")), reverse=True)
        arena.sort(key=lambda row: (str(row.get("date") or ""), str(row.get("session_time") or "")), reverse=True)
        # Keep session-specific Alyx context alongside the normalized row so the
        # React detail view can expose the same information as Streamlit.
        insertions = context.get("insertions", [])
        chronic_insertions = context.get("chronic_insertions", [])
        for row in [*sessions, *arena]:
            session_id = row.get("session_id")
            row["neuropixel"] = _clean([
                *(_for_session(insertions, session_id)),
                *(_for_session(chronic_insertions, session_id)),
            ])
            row["water_administrations"] = _clean(_for_session(context.get("water_administrations", []), session_id))
            row["water_restrictions"] = _clean(context.get("water_restrictions", []))
            row["surgeries"] = _clean(context.get("surgeries", []))
        sex = {"M": "Male", "F": "Female", "U": "Unknown"}.get(str(subject.get("sex", "")).upper(), subject.get("sex"))
        return {
            "available": True,
            "profile": [
                {"label": "SEX", "value": sex or "—"},
                {"label": "BIRTH DATE", "value": subject.get("birth_date") or "—"},
                {"label": "RESPONSIBLE USER", "value": subject.get("responsible_user") or "—"},
            ],
            "subject": _clean({
                key: subject.get(key) for key in
                ("alive", "water_restricted", "actual_severity", "adverse_effects")
            }),
            "sessions": sessions,
            "arena": arena,
            "tracking_figure": _tracking_figure(context, rows),
        }
