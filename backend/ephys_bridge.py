"""Electrophysiology API using the current Python analysis functions."""

from __future__ import annotations

import ast
import base64
from io import BytesIO
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from PIL import Image
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter1d

from backend.behavior_bridge import BehaviorService, figure_json
from dashboard.plots import behavior_figures
from backend.config import Settings
from dashboard.plots.probe import PROFILE_METRICS, build_profile_figure, prepare_profile
from dashboard.histology import native_histology_info, native_histology_slice
from dashboard.ephys_qc import heatmap as raw_qc_heatmap, load_saved_rms, prepare_display_rms


ROOT = Path(__file__).resolve().parents[1]
NAVY = "#263548"
PANEL_BG = "#F8FAFB"
MUTED = "#748091"
ALLEN_BREGMA_MLAPDV_UM = np.array([5739.0, 5400.0, 332.0])


def casefold_child(parent: Path, name: str) -> Path:
    direct = parent / name
    if direct.exists() or not parent.is_dir():
        return direct
    return next((child for child in parent.iterdir() if child.name.casefold() == name.casefold()), direct)


def casefold_path(base: Path, *parts) -> Path:
    value = Path(base)
    for part in parts:
        value = casefold_child(value, str(part))
    return value


ALIGNMENT_CHOICES = ("manual", "auto")


def alignment_choice_path(session_dir: Path, probe: str) -> Path:
    """Per-probe choice between the manual (histology) and the auto alignment, saved next to the
    proposal on the NAS so the pipeline (extract_snippets.py) reads the same decision."""
    return casefold_path(Path(session_dir), "auto_alignment", probe, "alignment_choice.json")


def read_alignment_choice(session_dir: Path, probe: str) -> dict:
    """``{"choice": "manual" | "auto", "manual_shift_um", "decided_at", "decided_by"}``, or ``{}`` when none was made.

    ``manual_shift_um`` (multiple of 50, > 0 = channels moved towards the brain surface, the sign of the
    auto-alignment offset) shifts the manual alignment along the track; see ``manual_shifted_path``."""
    try:
        with alignment_choice_path(session_dir, probe).open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) and value.get("choice") in ALIGNMENT_CHOICES else {}


def manual_shift_of(choice: dict) -> int:
    """The saved shift of the manual alignment in µm (0 when none)."""
    try:
        value = int(round(float(choice.get("manual_shift_um") or 0)))
    except (TypeError, ValueError):
        return 0
    return value


def manual_shifted_path(session_dir: Path, probe: str) -> Path:
    """Manual alignment moved by ``manual_shift_um`` along the track (written by the lab app)."""
    return casefold_path(Path(session_dir), "auto_alignment", probe, "channel_locations.manual_shifted.json")


def proposed_locations_path(session_dir: Path, probe: str) -> Path:
    return casefold_path(Path(session_dir), "auto_alignment", probe, "channel_locations.proposed.json")


def alignment_in_use(session_dir: Path, probe: str, manual_path: Path) -> tuple[Path, str]:
    """Channel table to use for a probe with a manual IBL alignment, and its kind."""
    proposed = proposed_locations_path(session_dir, probe)
    choice = read_alignment_choice(session_dir, probe)
    if choice.get("choice") == "auto" and proposed.is_file():
        return proposed, "auto"
    shifted = manual_shifted_path(session_dir, probe)
    if manual_shift_of(choice) and shifted.is_file():
        return shifted, "manual"
    return manual_path, "manual"


def discover(root: Path) -> pd.DataFrame:
    """Probe inventory. ``path`` is the channel table in use: the auto-alignment proposal when it
    was chosen for the probe, otherwise the manual IBL alignment (or the Brainreg track)."""
    rows = {}
    columns = ["mouse", "date", "probe", "path", "session_dir", "source", "alignment"]
    if not root.is_dir():
        return pd.DataFrame(columns=columns)
    for mouse_dir in sorted(item for item in root.iterdir() if item.is_dir()):
        for session_dir in sorted(item for item in mouse_dir.iterdir() if item.is_dir()):
            date = pd.to_datetime(session_dir.name.replace("_", "-"), errors="coerce")
            if pd.isna(date):
                continue
            date_text = date.strftime("%Y-%m-%d")
            alf = casefold_path(session_dir, "alf")
            if alf.is_dir():
                for probe_dir in sorted(item for item in alf.iterdir() if item.is_dir() and item.name.casefold().startswith("probe")):
                    locations = casefold_path(probe_dir, "channel_locations.json")
                    if locations.is_file():
                        key = (mouse_dir.name, date_text, probe_dir.name.casefold())
                        path, kind = alignment_in_use(session_dir, probe_dir.name, locations)
                        rows[key] = {"mouse": key[0], "date": key[1], "probe": key[2], "path": str(path),
                                     "session_dir": str(session_dir), "source": "IBL adjusted", "alignment": kind}
        tracks = casefold_path(mouse_dir, "brainreg", "segmentation", "atlas_space", "tracks")
        if tracks.is_dir():
            pattern = re.compile(rf"^{re.escape(mouse_dir.name)}_(?P<date>\d{{4}}_\d{{2}}_\d{{2}})_(?P<probe>probe\d+)$", re.I)
            for path in tracks.glob("*.npy"):
                match = pattern.match(path.stem)
                if match:
                    date = match.group("date").replace("_", "-")
                    probe = match.group("probe").casefold()
                    rows.setdefault((mouse_dir.name, date, probe), {"mouse": mouse_dir.name, "date": date, "probe": probe, "path": str(path), "session_dir": str(mouse_dir / match.group("date")), "source": "Brainreg initial", "alignment": "manual"})
    return pd.DataFrame(rows.values(), columns=columns)


def analysis_signature(path: Path, session_dir: str, probe: str) -> tuple:
    watched = [
        path, casefold_path(Path(session_dir), "alf", probe, "clusters.metrics.csv"),
        casefold_path(Path(session_dir), "alf", probe, "clusters.channels.npy"),
        casefold_path(Path(session_dir), "bombcell", probe, "bombcell_labels.csv"),
        casefold_path(Path(session_dir), "shift", probe, "alignment_affine.json"),
        casefold_path(Path(session_dir), "spikepack", f"{probe}.zarr", "validation.json"),
    ]
    return tuple((str(item), item.stat().st_mtime_ns, item.stat().st_size) for item in watched if item.exists())


def _runtime():
    function_names = {
        "brain_region_color", "load_probe_analysis",
        "build_activity_heatmap", "build_peri_bout_figure", "build_qc_figure",
        "build_qc_selectivity_figure", "load_probe_tracks", "load_obj_mesh",
        "fit_straight_probe", "clip_line_to_brain", "session_color", "build_probe_figure",
        "source_signature", "load_bombcell_mua_thresholds", "format_bombcell_threshold",
    }
    assignment_names = {
        "BRAIN_REGION_COLORS", "BRAIN_REGION_PALETTE", "QC_COLORS", "SESSION_PALETTE",
        "DEFAULT_BOMBCELL_MUA_THRESHOLDS", "BOMBCELL_CRITERION_LABELS",
    }
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in assignment_names for target in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in function_names:
            node.decorator_list = []
            nodes.append(node)
    missing = function_names - {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    if missing:
        raise RuntimeError(f"Missing app.py functions for the ephys bridge: {sorted(missing)}")
    namespace = {
        "style_detail_figure": behavior_figures.style_detail_figure,
        "Path": Path, "np": np, "pd": pd, "json": json, "go": go, "ast": ast,
        "make_subplots": make_subplots, "gaussian_filter1d": gaussian_filter1d,
        "hashlib": hashlib, "casefold_path": casefold_path,
        "Image": Image, "ALLEN_BREGMA_MLAPDV_UM": ALLEN_BREGMA_MLAPDV_UM,
        "BOMBCELL_CONFIG": Path.home() / "Documents" / "ephys" / "pipeline" / "config.py",
        "NAVY": NAVY, "PANEL_BG": PANEL_BG, "MUTED": MUTED,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "app.py"), "exec"), namespace)
    return namespace


RUNTIME = _runtime()


def _replay_runtime():
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    names = {"attach_ephys_to_replay", "build_replay_atlas_slices"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    missing = names - {node.name for node in nodes}
    if missing:
        raise RuntimeError(f"Missing app.py functions for the ephys bridge: {sorted(missing)}")
    for node in nodes:
        node.decorator_list = []
    namespace = {"np": np, "pd": pd, "Image": Image, "BytesIO": BytesIO,
                 "base64": base64, "brain_region_color": RUNTIME["brain_region_color"]}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "app.py"), "exec"), namespace)
    return namespace


REPLAY_RUNTIME = _replay_runtime()


@lru_cache(maxsize=8)
def _atlas_slices(annotation: str, structures: str, regions: tuple[str, ...]) -> dict:
    return REPLAY_RUNTIME["build_replay_atlas_slices"](
        annotation, None, structures, None, regions, 264.0,
    )


class EphysService:
    def __init__(self, settings: Settings, snapshots=None):
        self.settings = settings
        self.behavior = BehaviorService(settings.behavior_db)
        self.snapshots = snapshots

    def index(self) -> pd.DataFrame:
        """Probe inventory of the NAS, served from the refreshed snapshot when available."""
        if self.snapshots is not None:
            return self.snapshots.get("ephys_index")
        return discover(self.settings.ephys_root)

    def session_replay(self, mouse: str, date: str, version: str) -> dict:
        frame = self.index()
        rows = frame[(frame["mouse"].astype(str) == mouse) & (frame["date"] == date)]
        if rows.empty:
            return {"data": None, "reason": "No probe recording is available for this session."}
        behavior = self.behavior.frame(mouse)
        selected = behavior[(behavior["Date"].dt.strftime("%Y-%m-%d") == date) &
                            (behavior["Version"].astype(str) == version)]
        if selected.empty:
            return {"data": None, "reason": "Behavior session is unavailable."}
        row = selected.iloc[0]
        payload = behavior_figures.build_behavior_replay_payload(row, mouse, date)
        if payload is None:
            return {"data": None, "reason": "Behavior signals are unavailable for alignment."}
        items = []
        for probe_row in rows.itertuples(index=False):
            path = Path(probe_row.path)
            data = RUNTIME["load_probe_analysis"](
                str(path), analysis_signature(path, probe_row.session_dir, probe_row.probe),
                probe_row.source, probe_row.session_dir, probe_row.probe, (), include_activity=True,
            )
            alignment = data.get("alignment") or {}
            if not alignment:
                continue
            aligned_version = alignment.get("behavior_version")
            if aligned_version is not None and str(aligned_version) != version:
                continue
            items.append({"probe": probe_row.probe, "regional_activity": data.get("regional_activity"),
                          "alignment": alignment})
        if not items:
            return {"data": None, "reason": "No probe is aligned to this behavior session."}
        payload = REPLAY_RUNTIME["attach_ephys_to_replay"](payload, items)
        active_regions = tuple(dict.fromkeys(
            region for item in items for region in (item.get("regional_activity") or {}).get("regions", {})
        ))
        scene = self.probe_scene(mouse, date, items[0]["probe"], current_session_only=True, region_names=active_regions)
        return {"data": {"duration": payload["duration"], "probeActivities": payload["probeActivities"],
                         "scene": scene.get("figure"), "sceneReason": scene.get("reason")}, "reason": None}

    def inventory(self, mouse: str) -> dict | None:
        frame = self.index()
        frame = frame[frame["mouse"].astype(str) == str(mouse)].sort_values(["date", "probe"], ascending=[False, True])
        if frame.empty:
            return None
        sessions = []
        for date, group in frame.groupby("date", sort=False):
            sessions.append({
                "date": date,
                "probes": [{"probe": row.probe, "source": row.source} for row in group.itertuples(index=False)],
            })
        return {"mouse": mouse, "sessions": sessions}

    def histology_info(self, mouse: str) -> dict:
        folder = casefold_path(Path(self.settings.ephys_root) / str(mouse), "brainreg")
        downsampled = [folder / f"downsampled_brain_C{channel}.tiff" for channel in range(2)]
        if not folder.is_dir() or not any(path.is_file() for path in downsampled):
            return {"available": False, "count": 0, "channels": []}
        try:
            shape, available = native_histology_info(folder)
        except (OSError, ValueError, StopIteration):
            return {"available": False, "count": 0, "channels": []}
        channels = [index for index, exists in enumerate(available) if exists]
        return {
            "available": bool(channels),
            "count": int(shape[0]),
            "height": int(shape[1]),
            "width": int(shape[2]),
            "channels": channels,
        }

    def histology_slice(self, mouse: str, index: int) -> bytes | None:
        info = self.histology_info(mouse)
        if not info["available"] or not 0 <= index < info["count"]:
            return None
        folder = casefold_path(Path(self.settings.ephys_root) / str(mouse), "brainreg")
        packed = np.zeros((760, 760, 3), dtype=np.uint8)
        for channel in info["channels"]:
            frame = native_histology_slice(folder, index, channel, 760, 760)
            finite = frame[np.isfinite(frame)]
            if not finite.size:
                continue
            low, high = np.percentile(finite, (1, 99.95))
            normalized = np.clip((frame - low) / max(float(high - low), 1.0), 0, 1)
            packed[:, :, channel] = (normalized * 255).astype(np.uint8)
        buffer = BytesIO()
        Image.fromarray(packed).save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    def probe_scene(self, mouse: str, selected_date: str | None = None, selected_probe: str | None = None, current_session_only: bool = False, region_names: tuple[str, ...] = ()) -> dict:
        frame = self.index()
        frame = frame[frame["mouse"].astype(str) == str(mouse)].sort_values(["date", "probe"], ascending=[False, True])
        if frame.empty:
            return {"figure": None, "reason": "Ephys data not found", "sessions": []}
        selected_date = selected_date if selected_date in set(frame["date"]) else str(frame.iloc[0]["date"])
        if current_session_only:
            frame = frame[frame["date"] == selected_date]
        session_rows = frame[frame["date"] == selected_date]
        available_probes = session_rows["probe"].astype(str).tolist()
        selected_probe = selected_probe if selected_probe in available_probes else available_probes[0]
        records = frame[["mouse", "date", "probe", "path", "session_dir", "source"]].to_dict("records")
        tracks = RUNTIME["load_probe_tracks"](records, ())
        atlas = self.settings.atlas_dir
        brain_path = atlas / "meshes" / "997.obj"
        if not brain_path.is_file():
            return {"figure": None, "reason": f"Allen atlas mesh not found: {brain_path}", "sessions": self._session_cards(frame, tracks)}
        try:
            brain_mesh = RUNTIME["load_obj_mesh"](str(brain_path), ())
        except OSError as error:
            return {"figure": None, "reason": f"Unable to read Allen atlas mesh: {error}", "sessions": self._session_cards(frame, tracks)}
        region_meshes = {}
        region_ids = {"M2": 993, "STR": 477, "OFC": 714}
        structures_path = atlas / "structures.csv"
        if region_names and structures_path.is_file():
            structures = pd.read_csv(structures_path, usecols=["id", "acronym"])
            lookup = dict(zip(structures["acronym"].astype(str).str.upper(), structures["id"]))
            region_ids = {name: int(lookup[name.upper()]) for name in region_names[:8] if name.upper() in lookup}
        for region, structure_id in region_ids.items():
            path = atlas / "meshes" / f"{structure_id}.obj"
            if path.is_file():
                try:
                    region_meshes[region] = RUNTIME["load_obj_mesh"](str(path), ())
                except OSError:
                    continue
        annotation = atlas / "annotation.tiff"
        figure = RUNTIME["build_probe_figure"](
            tracks, brain_mesh, region_meshes=region_meshes,
            selected_session=selected_date, selected_probe=selected_probe,
            annotation_path=str(annotation) if annotation.is_file() else None,
            height=720, annotation_signature=None,
        )
        return {"figure": figure_json(figure), "reason": None, "sessions": self._session_cards(frame, tracks)}

    def _session_cards(self, frame: pd.DataFrame, tracks: list[dict]) -> list[dict]:
        behavior_counts = {}
        try:
            behavior = self.behavior.frame(str(frame.iloc[0]["mouse"]))
            behavior_counts = behavior.groupby(behavior["Date"].dt.strftime("%Y-%m-%d"))["Correct Bouts"].apply(lambda values: sum(len(np.asarray(value)) for value in values)).to_dict()
        except Exception:
            pass
        cards = []
        for date in frame["date"].drop_duplicates().tolist():
            selected = [track for track in tracks if track["date"] == date]
            cards.append({
                "date": date,
                "probes": sorted(track["probe"] for track in selected),
                "good_units": int(sum(track["good_units"] for track in selected)),
                "bouts": behavior_counts.get(date),
            })
        return cards

    def analysis(self, mouse: str, date: str, probe: str, include_activity: bool = True, profile_metric: str | None = None) -> dict | None:
        frame = self.index()
        rows = frame[(frame["mouse"].astype(str) == str(mouse)) & (frame["date"] == date) & (frame["probe"] == probe)]
        if rows.empty:
            return None
        row = rows.iloc[-1]
        path = Path(row["path"])
        behavior_row = None
        arrivals: tuple[float, ...] = ()
        try:
            behavior_frame = self.behavior.frame(mouse)
            behavior_rows = behavior_frame[behavior_frame["Date"].dt.strftime("%Y-%m-%d") == date]
            if not behavior_rows.empty:
                behavior_row = behavior_rows.iloc[-1]
                first_lick = behavior_figures.replay_numeric_array(behavior_row.get("Time First Lick"))
                values = behavior_figures.arrivals_from_traveling_epochs(behavior_row.get("Traveling Epochs"), len(first_lick))
                if not np.isfinite(values).any():
                    values = behavior_figures.replay_numeric_array(behavior_row.get("Onsite Acc Start Time"))
                arrivals = tuple(float(value) for value in values if np.isfinite(value))
        except Exception:
            behavior_row = None
        data = RUNTIME["load_probe_analysis"](
            str(path), analysis_signature(path, row["session_dir"], probe), row["source"],
            row["session_dir"], probe, arrivals, include_activity=include_activity,
        )
        units = data["units"]
        channels = data["channels"]
        labels = units["bombcell_label"].astype(str).value_counts().to_dict() if not units.empty else {}
        quality = RUNTIME["build_qc_figure"](units) if not units.empty else None
        selectivity = RUNTIME["build_qc_selectivity_figure"](units) if not units.empty else None
        activity = RUNTIME["build_activity_heatmap"](data["activity_heatmap"], height=430) if data.get("activity_heatmap") is not None else None
        peri = RUNTIME["build_peri_bout_figure"](data["peri_bout"], height=430) if data.get("peri_bout") is not None else None
        segments, profile_good, region_summary = prepare_profile(channels, units)
        available = [name for name in PROFILE_METRICS if name in profile_good and pd.to_numeric(profile_good[name], errors="coerce").notna().any()]
        metric = profile_metric if profile_metric in available or profile_metric == "good_units" else (available[0] if available else "good_units")
        profile = build_profile_figure(segments, profile_good, RUNTIME["brain_region_color"], metric=metric, region_summary=region_summary)
        columns = [column for column in ["unit_id", "bombcell_label", "brain_region", "depth_um", "num_spikes", "firing_rate", "snr", "presence_ratio", "rp_contamination", "amplitude_median", "drift_ptp"] if column in units]
        unit_rows = units[columns].replace({np.nan: None}).head(500).to_dict("records")
        raw_qc = None
        raw_qc_error = None
        rms_folder = Path(row["session_dir"]) / "alf" / probe
        rms_files = [rms_folder / f"_iblqc_ephysTimeRmsAP.{suffix}.npy" for suffix in ("rms", "timestamps")]
        if all(path.is_file() for path in rms_files):
            try:
                signature = tuple((path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in rms_files)
                times, values = load_saved_rms(str(rms_folder), signature)
                times, values = prepare_display_rms(times, values)
                raw_qc = raw_qc_heatmap(times, values, "", "Time (s)", "uV RMS")
                raw_qc.update_layout(title={"text": ""}, margin={"l": 65, "r": 60, "t": 20, "b": 45})
            except (OSError, ValueError) as error:
                raw_qc_error = str(error)
        replay = None
        if behavior_row is not None:
            try:
                replay = self.behavior.session(mouse, date, str(behavior_row["Version"]))
            except Exception:
                replay = None
        duration = data.get("duration_s")
        return {
            "cards": [
                {"label": "MOUSE", "value": mouse}, {"label": "SESSION", "value": date},
                {"label": "PROBE", "value": probe}, {"label": "SOURCE", "value": row["source"]},
                {"label": "UNITS", "value": str(len(units))},
                {"label": "GOOD UNITS", "value": str(int(labels.get("good", 0)))},
                {"label": "DURATION", "value": f"{float(duration) / 60:.1f} min" if pd.notna(duration) else "—"},
            ],
            "quality_figure": figure_json(quality), "selectivity_figure": figure_json(selectivity),
            "raw_qc_figure": figure_json(raw_qc), "raw_qc_error": raw_qc_error,
            "activity_figure": figure_json(activity),
            "peri_bout_figure": figure_json(peri), "profile_figure": figure_json(profile),
            "profile_metric": metric, "profile_metrics": available + (["good_units"] if "good_units" not in available else []),
            "units": unit_rows, "unit_count": int(len(units)), "replay": replay,
            "histology_available": self.histology_info(mouse)["available"],
        }
