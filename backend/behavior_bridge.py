"""Read-only bridge to the current Streamlit Mouse data implementation.

The Plotly builders are loaded from ``app.py`` with their decorators removed,
without importing or executing the Streamlit application. This deliberately
keeps one source of truth for scientific calculations, labels and colors while
the migration is progressive.
"""

from __future__ import annotations

import ast
import base64
from functools import lru_cache
import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import plotly.graph_objects as go
import plotly.io as pio
from matplotlib.colors import LinearSegmentedColormap, to_hex
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde
from sklearn.linear_model import LinearRegression

from backend.behavior_analysis_figure import behavior_analysis_figure, behavior_analysis_panels, stage_legend
from backend.data_cache import mirror_path
from dashboard.behavior import compact_progression_figure, recent_sessions
from dashboard.plots.behavior import (
    MIN_TASK_CORRECT_BOUTS,
    PROTOCOL_LABELS,
    compute_failures,
    count_licks,
    count_reward_per_bout,
    count_valid_bouts,
    count_licked_bouts,
    extract_bout_timeline_data,
    fit_exponential_trend_with_band,
    prepare_mouse_dataframe,
    prepare_session_arrays,
    valid_bout_mask_from_row,
    licked_bout_mask_from_row,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG_COLUMNS = ["Mouse_ID", "Date", "Version", "Protocol"]
NAVY = "#263548"
PANEL_BG = "#F8FAFB"
BEHAVIOR_PLOT_COLORS = {
    "blue": "#278DBB", "violet": "#7654A8", "green": "#31956E",
    "orange": "#D18432", "rose": "#C94E6B", "gray": "#9AA8B6",
}
BEHAVIOR_PROTOCOL_COLORS = {1: "#F4D35E", 2: "#F59E0B", 3: "#CF725E", 4: "#7C3AED"}


def source_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=8)
def _catalog(path: str, signature: tuple[int, int]) -> pd.DataFrame:
    frame = pd.read_feather(path, columns=CATALOG_COLUMNS)
    frame["Mouse_ID"] = frame["Mouse_ID"].astype(str)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    return frame


@lru_cache(maxsize=16)
def _mouse_frame(path: str, signature: tuple[int, int], mouse: str) -> pd.DataFrame:
    catalog = _catalog(path, signature)
    indices = catalog.index[catalog["Mouse_ID"] == str(mouse)].to_numpy()
    if not len(indices):
        return pd.DataFrame()
    table = feather.read_table(path, memory_map=True).take(pa.array(indices, type=pa.int64()))
    frame = table.to_pandas()
    frame, _ = prepare_mouse_dataframe(frame)
    return frame.sort_values("Date", kind="stable").reset_index(drop=True)


def load_behavior_mouse(path: str, signature, mouse_id: str) -> pd.DataFrame:
    return _mouse_frame(path, tuple(signature), str(mouse_id)).copy()


def _load_streamlit_builders() -> dict[str, object]:
    names = {
        "style_detail_figure", "_behavior_date_colors", "_finish_behavior_plot",
        "_valid_failure_values", "_failure_distribution_figure",
        "build_behavior_plot", "build_behavior_session_plot",
        "behavior_session_info_values",
        "replay_numeric_array", "arrivals_from_traveling_epochs",
        "replay_event_times", "infer_replay_sites",
        "build_behavior_replay_payload", "build_behavior_replay_html",
    }
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
    missing = names - {node.name for node in nodes}
    if missing:
        raise RuntimeError(f"Missing Streamlit bridge functions: {sorted(missing)}")
    namespace = {
        "np": np, "pd": pd, "go": go, "make_subplots": make_subplots,
        "html": html, "json": json,
        "LinearSegmentedColormap": LinearSegmentedColormap, "to_hex": to_hex,
        "gaussian_filter1d": gaussian_filter1d, "gaussian_kde": gaussian_kde,
        "LinearRegression": LinearRegression, "NAVY": NAVY, "PANEL_BG": PANEL_BG,
        "BEHAVIOR_PLOT_COLORS": BEHAVIOR_PLOT_COLORS,
        "BEHAVIOR_PROTOCOL_COLORS": BEHAVIOR_PROTOCOL_COLORS,
        "MIN_TASK_CORRECT_BOUTS": MIN_TASK_CORRECT_BOUTS,
        "PROTOCOL_LABELS": PROTOCOL_LABELS, "compute_failures": compute_failures,
        "count_licks": count_licks, "count_reward_per_bout": count_reward_per_bout,
        "count_valid_bouts": count_valid_bouts,
        "count_licked_bouts": count_licked_bouts,
        "extract_bout_timeline_data": extract_bout_timeline_data,
        "fit_exponential_trend_with_band": fit_exponential_trend_with_band,
        "prepare_session_arrays": prepare_session_arrays,
        "valid_bout_mask_from_row": valid_bout_mask_from_row,
        "licked_bout_mask_from_row": licked_bout_mask_from_row,
        "load_behavior_mouse": load_behavior_mouse,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "app.py"), "exec"), namespace)
    return namespace


BUILDERS = _load_streamlit_builders()


def figure_json(figure: go.Figure | None) -> dict | None:
    if figure is None:
        return None
    return _expand_plotly_arrays(json.loads(pio.to_json(figure, validate=False, pretty=False)))


def _expand_plotly_arrays(value):
    """Convert Plotly's compact binary arrays to ordinary JSON arrays for plotly.js."""
    if isinstance(value, dict) and set(("dtype", "bdata")) <= set(value):
        array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
        shape = value.get("shape")
        if shape:
            array = array.reshape(tuple(int(part.strip()) for part in str(shape).split(",")))
        return array.tolist()
    if isinstance(value, dict):
        return {key: _expand_plotly_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_plotly_arrays(item) for item in value]
    return value


def strategy_slope_figure(row: pd.Series) -> go.Figure | None:
    """Smoothed local slope of consecutive failures versus rewards during one session."""
    timeline = extract_bout_timeline_data(row)
    if timeline is None:
        return None
    rewards = np.asarray(count_reward_per_bout(row), dtype=float)
    failures = np.asarray(compute_failures(row), dtype=float)
    valid = licked_bout_mask_from_row(row)
    times = np.asarray(timeline["t_start"], dtype=float) + np.asarray(timeline["duration"], dtype=float) / 2
    count = min(len(rewards), len(failures), len(valid), len(times))
    if count < 5:
        return None
    rewards, failures, valid, times = rewards[:count], failures[:count], valid[:count], times[:count]
    usable = valid & np.isfinite(rewards) & np.isfinite(failures) & (failures > 0) & (rewards <= 7)
    window = max(5, min(25, count if count % 2 else count - 1))
    half = window // 2
    slopes = np.full(count, np.nan, dtype=float)
    for index in range(count):
        start, stop = max(0, index - half), min(count, index + half + 1)
        mask = usable[start:stop]
        x, y = rewards[start:stop][mask], failures[start:stop][mask]
        if len(x) >= 5 and len(np.unique(x)) >= 2:
            slopes[index] = float(LinearRegression().fit(x[:, None], y).coef_[0])
    finite = np.isfinite(slopes)
    if finite.sum() < 2:
        return None
    interpolated = np.interp(np.arange(count), np.flatnonzero(finite), slopes[finite])
    smoothed = gaussian_filter1d(interpolated, sigma=max(1.2, min(3.0, count / 35)), mode="nearest")
    neutral = 0.84
    extent = max(float(np.nanmax(np.abs(smoothed - neutral))), 1e-6)

    def segment_color(value: float) -> str:
        blue, middle, red = (39, 141, 187), (183, 194, 204), (201, 78, 107)
        if value <= neutral:
            ratio, start, end = max(0.0, 1.0 - (neutral - value) / extent), blue, middle
        else:
            ratio, start, end = min(1.0, (value - neutral) / extent), middle, red
        rgb = tuple(round(a + (b - a) * ratio) for a, b in zip(start, end))
        return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"

    figure = go.Figure()
    for index in range(len(times) - 1):
        segment_value = float((smoothed[index] + smoothed[index + 1]) / 2)
        figure.add_trace(go.Scatter(
            x=times[index:index + 2], y=smoothed[index:index + 2], mode="lines",
            showlegend=False, line={"color": segment_color(segment_value), "width": 2.8},
            customdata=[smoothed[index], smoothed[index + 1]],
            hovertemplate="%{x:.0f} s<br>Strategy slope: %{customdata:.3f}<extra></extra>",
        ))
    figure.add_hline(y=neutral, line={"color": "#AAB6C1", "width": 1, "dash": "dot"})
    figure.update_xaxes(title="Recording time (s)", showgrid=False)
    figure.update_yaxes(title="Slope", zeroline=False, gridcolor="#E2E8ED")
    figure.update_layout(
        height=185, showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 48, "r": 18, "t": 8, "b": 42}, font={"color": NAVY, "size": 10},
    )
    return figure


class BehaviorService:
    def __init__(self, database: Path, video_root: Path | None = None, ephys_root: Path | None = None):
        self.source_database = database
        self.video_root = video_root
        self.ephys_root = ephys_root

    @property
    def database(self) -> Path:
        """Local mirror of the Feather file when available, else the NAS file."""
        return mirror_path(self.source_database)

    def ephys_dates(self, mouse: str) -> set[str]:
        if self.ephys_root is None:
            return set()
        mouse_root = self.ephys_root / str(mouse)
        try:
            if not mouse_root.is_dir():
                return set()
            dates = set()
            for session_dir in mouse_root.iterdir():
                if not session_dir.is_dir() or not re.fullmatch(r"\d{4}_\d{2}_\d{2}", session_dir.name):
                    continue
                alf = session_dir / "alf"
                if alf.is_dir() and any(
                    probe.is_dir() and probe.name.casefold().startswith("probe")
                    and (probe / "channel_locations.json").is_file()
                    for probe in alf.iterdir()
                ):
                    dates.add(session_dir.name.replace("_", "-"))
            return dates
        except OSError:
            return set()

    def session_video(self, mouse: str, date: str, version: str) -> Path | None:
        if self.video_root is None:
            return None
        mouse_root = self.video_root / str(mouse)
        if not mouse_root.is_dir():
            return None
        rendered_version = str(version).strip()
        try:
            numeric_version = float(rendered_version)
            if numeric_version.is_integer():
                rendered_version = str(int(numeric_version))
        except ValueError:
            pass
        prefix = f"{date}_{rendered_version}_"
        matching_dirs = [
            session_dir for session_dir in mouse_root.iterdir()
            if session_dir.is_dir() and session_dir.name.casefold().startswith(prefix.casefold())
        ]
        for session_dir in matching_dirs:
            if not session_dir.is_dir() or not session_dir.name.casefold().startswith(prefix.casefold()):
                continue
            preferred = session_dir / f"CompressedCam_{mouse}_{session_dir.name}.preview.mp4"
            if preferred.is_file():
                return preferred
            preferred = session_dir / f"CompressedCam_{mouse}_{session_dir.name}.mp4"
            if preferred.is_file():
                return preferred
            candidates = sorted(
                path for path in session_dir.iterdir()
                if path.is_file() and path.name.casefold().startswith("compressedcam_")
                and path.suffix.casefold() in {".mp4", ".webm"}
            )
            if candidates:
                return next((path for path in candidates if path.suffix.casefold() == ".mp4"), candidates[0])
        return None

    def video_sync(self, video_path: Path | None, row, replay_origin: float) -> dict | None:
        if video_path is None:
            return None
        timestamp_path = video_path.parent / "Camera0Timestamps.bin"
        if not timestamp_path.is_file():
            return None
        camera = np.fromfile(timestamp_path, dtype="<f8")
        behavior = np.asarray(row.get("Timestamps"), dtype=float)
        behavior = behavior[np.isfinite(behavior)]
        valid = np.flatnonzero(np.isfinite(camera))
        if len(valid) < 2 or len(behavior) < 2:
            return None
        # Both streams share the acquisition clock; the behavior export has
        # already subtracted its clock origin. Anchor at the common session end.
        clock_origin = camera[valid[-1]] - behavior[-1]
        indices = valid[::60]
        if indices[-1] != valid[-1]:
            indices = np.append(indices, valid[-1])
        camera_times = camera[indices] - clock_origin - replay_origin
        increasing = np.r_[True, np.diff(camera_times) > 0]
        indices, camera_times = indices[increasing], camera_times[increasing]
        if len(indices) < 2:
            return None
        deltas = np.diff(camera[valid])
        positive = deltas[(deltas > 0.005) & (deltas < 0.05)]
        measured_fps = 1 / float(np.median(positive)) if len(positive) else 60
        fps = min((30, 60, 120), key=lambda rate: abs(rate - measured_fps))
        return {
            "behavior_times": camera_times.round(4).tolist(),
            "video_times": (indices / fps).round(4).tolist(),
        }

    def _signature(self) -> tuple[int, int]:
        if not self.database.is_file():
            raise FileNotFoundError("Behavior database is unavailable")
        return source_signature(self.database)

    def frame(self, mouse: str) -> pd.DataFrame:
        return load_behavior_mouse(str(self.database), self._signature(), mouse)

    def overview(self, mouse: str) -> dict | None:
        frame = self.frame(mouse)
        if frame.empty:
            return None
        sessions = recent_sessions(frame, limit=None)
        latest = sessions[0] if sessions else None
        protocols = pd.to_numeric(frame.get("Protocol"), errors="coerce")
        return {
            "mouse": mouse,
            "cards": [
                {"label": "MOUSE", "value": mouse},
                {"label": "LATEST SESSION", "value": latest["date"].strftime("%d %b %Y") if latest else "—"},
            ],
            "protocol_counts": [
                {"protocol": protocol, "label": label, "count": int(protocols.eq(protocol).sum())}
                for protocol, label in PROTOCOL_LABELS.items()
            ],
            "timeline": [
                {"date": item["date"].strftime("%Y-%m-%d"), "version": item["version"],
                 "protocol": item["protocol"], "label": item["label"]}
                for item in sessions
            ],
        }

    def sessions(self, mouse: str) -> list[dict]:
        frame = self.frame(mouse)
        ephys_dates = self.ephys_dates(mouse)
        if frame.empty:
            return []
        versions_by_date = {}
        if self.ephys_root is not None:
            for date in ephys_dates:
                session_dir = self.ephys_root / str(mouse) / date.replace("-", "_")
                versions = set()
                for alignment_path in (session_dir / "shift").glob("probe*/alignment_affine.json"):
                    try:
                        alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
                        if alignment.get("qc_pass") is True and alignment.get("behavior_version") is not None:
                            versions.add(str(alignment["behavior_version"]))
                    except (OSError, ValueError, TypeError):
                        continue
                versions_by_date[date] = versions
        counts_by_date = frame["Date"].dt.strftime("%Y-%m-%d").value_counts()
        ordered = frame.assign(_version=pd.to_numeric(frame["Version"], errors="coerce")).sort_values(
            ["Date", "_version"], ascending=[False, False], kind="stable", na_position="last"
        )
        items = []
        for _, row in ordered.iterrows():
            date = row["Date"].strftime("%Y-%m-%d")
            protocol_code = int(row["Protocol"]) if pd.notna(row["Protocol"]) else None
            protocol = PROTOCOL_LABELS.get(protocol_code, f"Protocol {protocol_code}") if protocol_code is not None else "—"
            recording_type = pd.to_numeric(row.get("Recording Type"), errors="coerce")
            if date in ephys_dates and versions_by_date.get(date):
                has_ephys = str(row["Version"]) in versions_by_date[date]
            elif counts_by_date.get(date, 0) == 1:
                has_ephys = date in ephys_dates or (pd.notna(recording_type) and int(recording_type) == 2)
            else:
                has_ephys = False
            items.append({
                "date": date,
                "version": str(row["Version"]),
                "protocol": protocol,
                "has_ephys": has_ephys,
                "label": f"{date} · {protocol} · v{row['Version']}" + (" · NP recording" if has_ephys else ""),
            })
        return items

    def analysis(self, mouse: str) -> dict | None:
        signature = self._signature()
        plots = {
            name: BUILDERS["build_behavior_plot"](str(self.database), signature, mouse, name)
            for name in ("training_outcomes", "histogram_kde_failures", "kde_failures_by_session", "regression")
        }
        return figure_json(behavior_analysis_figure(plots, self.frame(mouse)))

    def analysis_cards(self, mouse: str) -> dict | None:
        """Card layout: one small figure per panel plus the stage colours for the shared legend."""
        signature = self._signature()
        plots = {
            name: BUILDERS["build_behavior_plot"](str(self.database), signature, mouse, name)
            for name in ("training_outcomes", "histogram_kde_failures", "kde_failures_by_session", "regression")
        }
        panels = behavior_analysis_panels(plots, self.frame(mouse))
        if not panels:
            return None
        return {
            "legend": stage_legend(plots.get("training_outcomes")),
            "panels": [{**panel, "figure": figure_json(panel["figure"])} for panel in panels],
        }

    def session(self, mouse: str, date: str, version: str) -> dict | None:
        frame = self.frame(mouse)
        rows = frame[
            (frame["Date"].dt.strftime("%Y-%m-%d") == date)
            & (frame["Version"].astype(str) == str(version))
        ]
        if rows.empty:
            return None
        row = rows.iloc[0]
        values = BUILDERS["behavior_session_info_values"](row)
        signature = self._signature()
        figures = {
            name: figure_json(BUILDERS["build_behavior_plot"](
                str(self.database), signature, mouse, name, (date, str(version))
            ))
            for name in ("session_timeline", "session_rewards_failures", "session_failure_distribution")
        }
        figures["session_strategy_slope"] = figure_json(strategy_slope_figure(row))
        replay_payload = BUILDERS["build_behavior_replay_payload"](row, mouse, date)
        replay_duration = float(replay_payload.get("duration", 0)) if replay_payload is not None else 0
        if replay_duration > 0:
            origin = float(replay_payload["timeOrigin"])
            timeline_traces = (figures.get("session_timeline") or {}).get("data", [])
            for trace in timeline_traces:
                trace["x"] = (np.asarray(trace.get("x", []), dtype=float) - origin).tolist()
            for trace in (figures.get("session_strategy_slope") or {}).get("data", []):
                trace["x"] = (np.asarray(trace.get("x", []), dtype=float) - origin).tolist()
            timeline_layout = (figures.get("session_timeline") or {}).setdefault("layout", {})
            timeline_layout.setdefault("xaxis", {})["range"] = [0, replay_duration]
            timeline_layout["margin"] = {"l": 44, "r": 18, "t": 24, "b": 32}
            strategy_layout = (figures.get("session_strategy_slope") or {}).setdefault("layout", {})
            strategy_layout.setdefault("xaxis", {})["range"] = [0, replay_duration]
            strategy_layout["margin"] = {"l": 44, "r": 18, "t": 6, "b": 30}
        replay_html = None
        if replay_payload is not None:
            replay_html = BUILDERS["build_behavior_replay_html"](
                replay_payload, behavior_only=True, compact=True,
            )
            if replay_html:
                replay_html = replay_html.replace(
                    "</style>",
                    ".stage-card{background:transparent!important;border-color:transparent!important;} .event-toast{display:none!important;} .behavior-only.compact .top-grid{grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:44px!important;} .behavior-only.compact .top-item{padding-top:0!important;} .behavior-only.compact .top-item>.trace-title{margin-bottom:3px!important;} .behavior-only.compact .stage-card,.behavior-only.compact #scene{height:175px!important;} .behavior-only.compact .behavior-side-slot .timeline-column{row-gap:6px!important;} .behavior-only.compact .behavior-side-slot .timeline-card{display:flex!important;flex-direction:column!important;align-items:stretch!important;width:100%!important;padding:0 2px!important;} .behavior-only.compact .behavior-side-slot .trace-title{display:block!important;width:100%!important;height:auto!important;margin:0 0 2px!important;line-height:1.2!important;} .behavior-only.compact .behavior-side-slot .timeline-canvas{display:block!important;width:100%!important;flex:none!important;} .behavior-only.compact .behavior-side-slot #eventTimeline{height:145px!important;} .behavior-only.compact .controls{margin-top:1px!important;}\n</style>",
                    1,
                )
                replay_html = replay_html.replace(
                    '<div class="timeline-card">\n              <div class="trace-title"><strong>Speed</strong></div>\n              <canvas class="timeline-canvas" id="speedTimeline"></canvas>\n            </div>',
                    "",
                    1,
                ).replace("drawSpeedTimeline(t);", "", 1)
                replay_html = re.sub(
                    r"(?m)^\s*(?:const speedTimeline = document\.getElementById\('speedTimeline'\);|function (?:smoothedSpeed|drawSpeedTimeline)\([^\n]*)\n",
                    "",
                    replay_html,
                )
                replay_html = replay_html.replace(
                    "const progress=Math.max(0,Math.min(1,t/D.duration));ctx.fillStyle='rgba(255,255,255,.09)';rounded(ctx,margin,h-36,trackW,4,2).fill();ctx.fillStyle='#8B75C9';rounded(ctx,margin,h-36,trackW*progress,4,2).fill();",
                    "",
                    1,
                )
                replay_html = replay_html.replace(
                    "const bg=ctx.createLinearGradient(0,0,w,h);bg.addColorStop(0,'#0C1624');bg.addColorStop(1,'#172538');ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);",
                    "ctx.clearRect(0,0,w,h);",
                    1,
                )
                replay_html = replay_html.replace(
                    "else if(replayShell.classList.contains('compact')) height=height===270?235:100;",
                    "else if(replayShell.classList.contains('compact')) height=height===270?175:height===135?145:86;",
                    1,
                )
                # Draw once after the iframe has received its final layout;
                # this keeps the initial scene, speed and event canvases visible
                # without starting playback.
                replay_html = replay_html.replace("render(0);", "render(0); setTimeout(() => render(0), 0);", 1)
                replay_html = replay_html.replace(
                    "let currentTime = 0, previousTime = 0, playing = false, frameStamp = null;",
                    "let currentTime = 0, previousTime = 0, playing = false, frameStamp = null, lastParentPublish = 0;",
                    1,
                )
                replay_html = replay_html.replace(
                    "if(performance.now()>toastUntil)toast.classList.remove('show');",
                    "if(performance.now()>toastUntil)toast.classList.remove('show');if(performance.now()-lastParentPublish>100){lastParentPublish=performance.now();window.parent.postMessage({type:'replayState',time:currentTime,playing},'*');}",
                    1,
                )
                replay_html = replay_html.replace(
                    "window.addEventListener('resize',()=>render(currentTime));",
                    "window.addEventListener('resize',()=>render(currentTime));window.addEventListener('message',event=>{const data=event.data||{};if(data.type==='setReplayTime'){const next=Number(data.time);if(Number.isFinite(next)){previousTime=currentTime;currentTime=Math.max(0,Math.min(D.duration,next));frameStamp=null;render(currentTime);}}});",
                    1,
                )
        return {
            "mouse": mouse, "date": date, "version": str(version),
            "cards": [{"label": label, "value": str(value)} for label, value in values],
            "figures": figures,
            "replay_duration": replay_duration,
            "replay_html": replay_html,
            "has_video": (video_path := self.session_video(mouse, date, version)) is not None,
            "video_sync": self.video_sync(video_path, row, float(replay_payload["timeOrigin"])) if replay_payload is not None else None,
        }


@lru_cache(maxsize=4)
def _correct_bouts(path: str, signature: tuple[int, int]) -> dict[tuple[str, str], int]:
    """Correct bouts per (mouse, ISO day), summed over the day's sessions, read without pandas lists."""
    import pyarrow.compute as pc

    table = feather.read_table(path, columns=["Mouse_ID", "Date", "Correct Bouts"], memory_map=True)
    column = table["Correct Bouts"].combine_chunks()
    flags = pc.fill_null(column.flatten(), False).to_numpy(zero_copy_only=False).astype(np.int64)
    parents = pc.list_parent_indices(column).to_numpy()
    counts = np.bincount(parents, weights=flags, minlength=len(column)).astype(int)
    days = pd.to_datetime(pd.Series(table["Date"].to_pylist()), errors="coerce").dt.strftime("%Y-%m-%d")
    totals: dict[tuple[str, str], int] = {}
    for mouse, day, count in zip(table["Mouse_ID"].to_pylist(), days, counts):
        if mouse is None or not isinstance(day, str):
            continue
        key = (str(mouse).strip().upper(), day)
        totals[key] = totals.get(key, 0) + int(count)
    return totals


def correct_bouts_by_session(path: Path) -> dict[tuple[str, str], int]:
    """Correct bouts of each behavior day, keyed by (upper-case mouse, YYYY-MM-DD). Empty if the database is missing."""
    path = mirror_path(Path(path))
    try:
        return _correct_bouts(str(path), source_signature(path))
    except (OSError, KeyError, ValueError, pa.ArrowException):
        return {}
