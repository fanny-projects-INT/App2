"""Read-only Arena tests service using the current Python metric pipeline."""

from __future__ import annotations

import ast
import html
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
import pandas as pd

from backend.config import Settings
from dashboard import arena as arena_metrics


ROOT = Path(__file__).resolve().parents[1]
ASSAYS = {
    "OFT": {"table": "oft_sessions", "date": "oft_date", "color": "#4D9FC7"},
    "LDT": {"table": "ldt_sessions", "date": "ldt_date", "color": "#80639A"},
    "SIT": {"table": "sit_sessions", "date": "sit_date", "color": "#D99A48"},
}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
OPENFIELD_SKELETON_CORE_POINTS = ("nose", "neck", "torso", "tail_base")
OPENFIELD_BEHAVIOR_COLORS = {
    "Static": "#6C7890", "Walking": "#4D9FC7", "Running": "#2B7FA8",
    "Rearing": "#80639A", "Wall Rearing": "#B06A9A", "Grooming": "#4F9D7D",
    "Freezing": "#D99A48",
}


def _load_overlay_builders():
    names = {
        "load_openfield_skeleton_overlay", "build_openfield_video_overlay_html",
        "load_openfield_behavior_sidecar", "build_openfield_behavior_sidecar_html",
    }
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
    namespace = {
        "np": np, "pd": pd, "html": html, "json": json,
        "OPENFIELD_SKELETON_CORE_POINTS": OPENFIELD_SKELETON_CORE_POINTS,
        "OPENFIELD_BEHAVIOR_COLORS": OPENFIELD_BEHAVIOR_COLORS,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "app.py"), "exec"), namespace)
    return namespace


OVERLAY = _load_overlay_builders()


def _visible(mouse: str) -> bool:
    return mouse.strip().upper() not in {"000", "001", "VF000", "VF001"}


def discover_sessions(root: Path) -> pd.DataFrame:
    columns = ["mouse", "assay", "date", "session_dir", "videos", "csv_files"]
    rows = {}
    if not root.is_dir():
        return pd.DataFrame(columns=columns)
    for mouse_dir in sorted(item for item in root.iterdir() if item.is_dir() and _visible(item.name)):
        for assay_dir in sorted(item for item in mouse_dir.iterdir() if item.is_dir() and item.name.upper() in ASSAYS):
            assay = assay_dir.name.upper()
            for session_dir in sorted(item for item in assay_dir.iterdir() if item.is_dir()):
                date = pd.to_datetime(session_dir.name.replace("_", "-"), errors="coerce")
                if pd.isna(date):
                    continue
                key = (mouse_dir.name, assay, date.strftime("%Y-%m-%d"))
                rows[key] = {
                    "mouse": mouse_dir.name, "assay": assay, "date": key[2],
                    "session_dir": str(session_dir),
                    "videos": sorted(str(path) for path in session_dir.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES),
                    "csv_files": sorted(str(path) for path in session_dir.rglob("*.csv")),
                }
    incoming = root / "incomming" / "SIT"
    if incoming.is_dir():
        pattern = re.compile(r"^(VF\d+)_(\d{4}_\d{2}_\d{2})_SIT(?:_|\b)", re.I)
        for video in sorted(item for item in incoming.iterdir() if item.is_file() and item.suffix.lower() in VIDEO_SUFFIXES):
            match = pattern.match(video.stem)
            if not match:
                continue
            key = (match.group(1).upper(), "SIT", match.group(2).replace("_", "-"))
            row = rows.setdefault(key, {"mouse": key[0], "assay": "SIT", "date": key[2], "session_dir": str(incoming), "videos": [], "csv_files": []})
            row["videos"].append(str(video))
    for key, row in list(rows.items()):
        if row["assay"] == "SIT":
            stems = [Path(path).stem.casefold() for path in row["videos"]]
            if not any("alone" in stem for stem in stems) or not any("visitor" in stem for stem in stems):
                del rows[key]
    return pd.DataFrame(sorted(rows.values(), key=lambda row: (row["mouse"], row["date"], row["assay"])), columns=columns)


def _legacy_table(database: Path, table: str) -> pd.DataFrame:
    if not database.is_file():
        return pd.DataFrame()
    try:
        with sqlite3.connect(database) as connection:
            return pd.read_sql_query(f'SELECT * FROM "{table}"', connection)
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame()


def metric_name(name: str) -> str:
    value = re.sub(r"^(OFT|LDT|SIT)_", "", name)
    return value.replace("_", " ").strip().title()


def metric_value(name: str, value) -> str:
    value = pd.to_numeric(value, errors="coerce")
    if pd.isna(value):
        return "—"
    lower = name.lower()
    if "ratio" in lower:
        return f"{100 * float(value):.1f}%"
    if "cm_per_min" in lower:
        return f"{float(value):.1f} cm/min"
    if "cm_s" in lower:
        return f"{float(value):.2f} cm/s"
    return f"{float(value):.2f}"


class ArenaService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def _data(self, mouse: str):
        inventory = discover_sessions(self.settings.openfield_root)
        selected = inventory[inventory["mouse"].astype(str) == str(mouse)].copy()
        if selected.empty:
            return selected, {assay: pd.DataFrame() for assay in ASSAYS}, []
        legacy = {assay: _legacy_table(self.settings.behavior_metrics_db, config["table"]) for assay, config in ASSAYS.items()}
        frames, errors = arena_metrics.collect_metrics(selected, legacy)
        return selected.sort_values(["date", "assay"], ascending=[False, True]), frames, errors

    @staticmethod
    def _metric_cards(frame: pd.DataFrame, assay: str, values) -> list[dict]:
        columns = [column for column in frame.columns if str(column).startswith(f"{assay}_") and pd.api.types.is_numeric_dtype(frame[column])]
        return [{"label": metric_name(column), "value": metric_value(column, values.get(column)), "color": ASSAYS[assay]["color"]} for column in columns]

    def overview(self, mouse: str) -> dict | None:
        inventory, frames, errors = self._data(mouse)
        if inventory.empty:
            return None
        counts = inventory.drop_duplicates(["assay", "date"])["assay"].value_counts()
        metrics = {}
        for assay, frame in frames.items():
            date_column = ASSAYS[assay]["date"]
            mouse_frame = frame[frame["mouse"].astype(str) == str(mouse)] if not frame.empty and "mouse" in frame else pd.DataFrame()
            numeric = [column for column in mouse_frame.columns if str(column).startswith(f"{assay}_") and pd.api.types.is_numeric_dtype(mouse_frame[column])]
            metrics[assay] = self._metric_cards(mouse_frame, assay, mouse_frame[numeric].mean()) if not mouse_frame.empty and numeric else []
        return {
            "cards": [{"label": "MOUSE", "value": mouse}] + [{"label": f"{assay} SESSIONS", "value": str(int(counts.get(assay, 0)))} for assay in ASSAYS],
            "metrics": metrics, "errors": errors,
            "sessions": [
                {"mouse": row.mouse, "assay": row.assay, "date": row.date, "label": f"{row.date} · {row.assay}"}
                for row in inventory.itertuples(index=False)
            ],
        }

    def session(self, mouse: str, assay: str, date: str) -> dict | None:
        assay = assay.upper()
        inventory, frames, errors = self._data(mouse)
        rows = inventory[(inventory["assay"] == assay) & (inventory["date"] == date)]
        if rows.empty or assay not in ASSAYS:
            return None
        row = rows.iloc[-1]
        frame = frames[assay]
        date_column = ASSAYS[assay]["date"]
        selected = frame[(frame["mouse"].astype(str) == str(mouse)) & (pd.to_datetime(frame[date_column], errors="coerce").dt.strftime("%Y-%m-%d") == date)] if not frame.empty and "mouse" in frame and date_column in frame else pd.DataFrame()
        metric_row = selected.iloc[-1] if not selected.empty else pd.Series(dtype=object)
        duration = pd.to_numeric(metric_row.get("duration_min"), errors="coerce")
        fps = pd.to_numeric(metric_row.get("fps"), errors="coerce")
        videos = [Path(path) for path in row["videos"]]
        clean_video = next((path for path in videos if path.stem.lower().endswith("_clean") and path.suffix.lower() == ".mp4"), None)
        tracking = next((Path(path) for path in row["csv_files"] if Path(path).stem.lower().startswith("remapped_cropped_") and Path(path).stem.lower().endswith("_clean")), None)
        prediction = next((Path(path) for path in row["csv_files"] if "behavior" in Path(path).stem.lower()), None)
        overlay_html = sidecar_html = None
        effective_fps = float(fps) if pd.notna(fps) else 50.0
        if tracking and tracking.is_file():
            stat = tracking.stat()
            payload = OVERLAY["load_openfield_skeleton_overlay"](str(tracking), stat.st_size, stat.st_mtime_ns, effective_fps)
            if payload:
                overlay_html = OVERLAY["build_openfield_video_overlay_html"](payload, f"{mouse}-{assay}-{date}")
        if prediction and prediction.is_file():
            stat = prediction.stat()
            payload = OVERLAY["load_openfield_behavior_sidecar"](str(prediction), stat.st_size, stat.st_mtime_ns, effective_fps)
            if payload:
                sidecar_html = OVERLAY["build_openfield_behavior_sidecar_html"](payload)
        return {
            "cards": [
                {"label": "Test", "value": assay}, {"label": "Date", "value": date},
                {"label": "Duration", "value": f"{float(duration):.1f} min" if pd.notna(duration) else "—"},
                {"label": "Frame rate", "value": f"{float(fps):.1f} fps" if pd.notna(fps) else "—"},
                {"label": "Phases" if assay == "SIT" else "Videos", "value": str(len(videos))},
            ],
            "metrics": self._metric_cards(frame, assay, metric_row), "errors": errors,
            "has_video": clean_video is not None, "overlay_html": overlay_html, "sidecar_html": sidecar_html,
        }

    def video(self, mouse: str, assay: str, date: str) -> Path | None:
        inventory = discover_sessions(self.settings.openfield_root)
        rows = inventory[(inventory["mouse"].astype(str) == str(mouse)) & (inventory["assay"] == assay.upper()) & (inventory["date"] == date)]
        if rows.empty:
            return None
        return next((Path(path) for path in rows.iloc[-1]["videos"] if Path(path).stem.lower().endswith("_clean") and Path(path).suffix.lower() == ".mp4"), None)
