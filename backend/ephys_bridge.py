"""Electrophysiology API on top of dashboard.ephys (probe analysis and figures)."""

from __future__ import annotations

from io import BytesIO
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from backend.behavior_bridge import BehaviorService, figure_json
from backend import neural
from dashboard import ephys
from dashboard.ephys import casefold_path, result_path, results_sorted_at, results_status
from dashboard.plots import behavior_figures
from backend.config import Settings
from dashboard.plots.probe import PROFILE_METRICS, build_profile_figure, prepare_profile
from dashboard.histology import native_histology_info, native_histology_view, native_layout
from dashboard.ephys_qc import heatmap as raw_qc_heatmap, load_saved_rms, prepare_display_rms


ROOT = Path(__file__).resolve().parents[1]


ALIGNMENT_CHOICES = ("manual", "auto")
#: How much the Alignment tab agrees with itself (histology, decoders, units, RMS), as in IBL's alignment QC.
ALIGNMENT_CONFIDENCES = ("high", "medium", "low")
CONFIDENCE_KEYS = ("confidence", "confidence_note", "confidence_at", "confidence_by")
CHOICE_KEYS = ("choice", "manual_shift_um", "decided_at", "decided_by")


def alignment_choice_path(session_dir: Path, probe: str) -> Path:
    """Per-probe choice between the manual (histology) and the auto alignment, saved next to the
    proposal on the NAS so the pipeline (extract_snippets.py) reads the same decision."""
    return casefold_path(Path(session_dir), "auto_alignment", probe, "alignment_choice.json")


def read_alignment_choice(session_dir: Path, probe: str) -> dict:
    """``{"choice": "manual" | "auto", "manual_shift_um", "decided_at", "decided_by"}`` plus the alignment confidence
    (``confidence``: high | medium | low, ``confidence_note``, ``confidence_at``, ``confidence_by``); either part may be
    absent, and ``{}`` when neither was saved.

    ``manual_shift_um`` (multiple of 50, > 0 = channels moved towards the brain surface, the sign of the
    auto-alignment offset) shifts the manual alignment along the track; see ``manual_shifted_path``."""
    try:
        with alignment_choice_path(session_dir, probe).open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError):
        return {}
    if not isinstance(value, dict):
        return {}
    out = {key: value[key] for key in CHOICE_KEYS if key in value} if value.get("choice") in ALIGNMENT_CHOICES else {}
    if value.get("confidence") in ALIGNMENT_CONFIDENCES:
        out.update({key: value[key] for key in CONFIDENCE_KEYS if key in value})
    return out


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
        path, result_path(session_dir, "alf", probe, "clusters.metrics.csv"),
        result_path(session_dir, "alf", probe, "clusters.channels.npy"),
        result_path(session_dir, "bombcell", probe, "bombcell_labels.csv"),
        result_path(session_dir, "shift", probe, "alignment_affine.json"),
        result_path(session_dir, "spikepack", f"{probe}.zarr", "validation.json"),
    ]
    return tuple((str(item), item.stat().st_mtime_ns, item.stat().st_size) for item in watched if item.exists())


@lru_cache(maxsize=8)
def _atlas_slices(annotation: str, structures: str, regions: tuple[str, ...]) -> dict:
    return ephys.build_replay_atlas_slices(
        annotation, None, structures, None, regions, 264.0,
    )


class EphysService:
    def __init__(self, settings: Settings, snapshots=None):
        self.settings = settings
        self.behavior = BehaviorService(settings.behavior_db)
        self.snapshots = snapshots
        self.spikes = neural.SpikeCache()
        self._raw_cache: dict = {}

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
            data = ephys.load_probe_analysis(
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
        payload = ephys.attach_ephys_to_replay(payload, items)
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

    def warm_histology(self) -> None:
        """Compute (or load) the histology layout of every mouse with a light-sheet stack."""
        root = Path(self.settings.ephys_root)
        try:
            mice = sorted(item for item in root.iterdir() if item.is_dir())
        except OSError:
            return
        for mouse_dir in mice:
            folder = casefold_path(mouse_dir, "fiji")
            try:
                if any(folder.glob("brain_C*.tif")):
                    native_layout(folder)
            except Exception:  # noqa: BLE001 - a broken stack must not stop the others
                continue

    def histology_slice(self, mouse: str, index: int, mode: str = "merge", preview: bool = False) -> bytes | None:
        """A native light-sheet slice cropped to the brain, one channel in grey ("0", "1") or both
        ("merge": channel 0 green, channel 1 magenta), with the same contrast for every slice."""
        info = self.histology_info(mouse)
        if not info["available"] or not 0 <= index < info["count"] or mode not in ("0", "1", "merge"):
            return None
        folder = casefold_path(Path(self.settings.ephys_root) / str(mouse), "fiji")
        try:
            # Preview: small and quick, shown while the slider moves; the full view comes on release.
            frame = native_histology_view(folder, index, mode, max_size=420, preview=True) if preview else native_histology_view(folder, index, mode)
        except IndexError:
            return None
        buffer = BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=70 if preview else 90)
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
        tracks = ephys.load_probe_tracks(records, ())
        atlas = self.settings.atlas_dir
        brain_path = atlas / "meshes" / "997.obj"
        if not brain_path.is_file():
            return {"figure": None, "reason": f"Allen atlas mesh not found: {brain_path}", "sessions": self._session_cards(frame, tracks)}
        try:
            brain_mesh = ephys.load_obj_mesh(str(brain_path), ())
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
                    region_meshes[region] = ephys.load_obj_mesh(str(path), ())
                except OSError:
                    continue
        annotation = atlas / "annotation.tiff"
        figure = ephys.build_probe_figure(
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

    def _probe_row(self, mouse: str, date: str, probe: str):
        frame = self.index()
        rows = frame[(frame["mouse"].astype(str) == str(mouse)) & (frame["date"] == date) & (frame["probe"] == probe)]
        return None if rows.empty else rows.iloc[-1]

    def probe_spikes(self, mouse: str, date: str, probe: str) -> neural.ProbeSpikes | None:
        """Units, spikes (behavior clock) and bout events of a probe, kept in memory for the next requests."""
        row = self._probe_row(mouse, date, probe)
        if row is None:
            return None
        path, session_dir = Path(row["path"]), Path(row["session_dir"])
        key = (str(path), analysis_signature(path, str(session_dir), probe))

        def load() -> neural.ProbeSpikes:
            data = ephys.load_probe_analysis(str(path), key[1], row["source"], str(session_dir), probe, (), include_activity=False)
            sync = data.get("alignment") or {}
            if not sync:
                raise FileNotFoundError("This probe is not synchronised with the behavior (no shift/alignment_affine.json)")
            from spikepack import read_zarr
            packed = read_zarr(result_path(session_dir, "spikepack", f"{probe}.zarr"))
            units = data["units"]
            raw = np.asarray(packed["times"])
            a, b = float(sync.get("a", 1.0)), float(sync.get("b", 0.0))
            times, offsets = neural.group_spikes(raw, np.asarray(packed["labels"]), len(units), a, b)
            behavior = self.behavior.frame(mouse)
            sessions = behavior[behavior["Date"].dt.strftime("%Y-%m-%d") == date]
            version = sync.get("behavior_version")
            if version is not None and (sessions["Version"].astype(str) == str(version)).any():
                sessions = sessions[sessions["Version"].astype(str) == str(version)]
            events = neural.bout_events(sessions.iloc[-1]) if not sessions.empty else neural.bout_events({})
            waveforms_path = result_path(session_dir, "alf", probe, "clusters.waveforms.npy")
            waveforms = np.load(waveforms_path, mmap_mode="r") if waveforms_path.is_file() else None
            return neural.ProbeSpikes(units=units, times=times, offsets=offsets, events=events,
                                      start_s=a * float(raw[0]) + b if len(raw) else 0.0,
                                      stop_s=a * float(raw[-1]) + b if len(raw) else 0.0, waveforms=waveforms, clock=(a, b))

        return self.spikes.get(key, load)

    def population(self, mouse: str, date: str, probe: str, event: str) -> dict | None:
        data = self.probe_spikes(mouse, date, probe)
        if data is None:
            return None
        result = neural.population(data, event)
        # Correct bouts only for now (the error and missed responses are still computed).
        figures = neural.population_figures(result, outcomes=("Correct",))
        return {"event": event, "events": [{"key": key, "label": label} for key, (label, _) in neural.EVENTS.items()],
                "trials": result["trials"], "total_trials": result["total_trials"], "good_units": int(len(result["units"])),
                "regions": [{"region": item["region"], "units": item["units"]} for item in result["regions"]],
                "regions_figure": figure_json(figures["regions_figure"]), "units_figure": figure_json(figures["units_figure"])}

    def units(self, mouse: str, date: str, probe: str) -> dict | None:
        data = self.probe_spikes(mouse, date, probe)
        if data is None:
            return None
        return {"units": neural.unit_table(data), "events": [{"key": key, "label": label} for key, (label, _) in neural.EVENTS.items()]}

    def unit(self, mouse: str, date: str, probe: str, unit_id: int, event: str) -> dict | None:
        data = self.probe_spikes(mouse, date, probe)
        if data is None:
            return None
        figures = neural.unit_figures(data, unit_id, event)
        return {key: figure_json(value) if key.endswith("_figure") else value for key, value in figures.items()}

    def unit_waveform(self, mouse: str, date: str, probe: str, unit_id: int) -> dict | None:
        """Mean waveform with 50 raw spikes behind it (a few seconds: the spikes are read from the raw file)."""
        data = self.probe_spikes(mouse, date, probe)
        if data is None:
            return None
        raw = self.unit_raw_waveforms(mouse, date, probe, data, unit_id)
        return {"waveform_figure": figure_json(neural.waveform_figure(data, unit_id, raw)), "raw_spikes": 0 if raw is None else int(len(raw))}

    def unit_raw_waveforms(self, mouse: str, date: str, probe: str, data: neural.ProbeSpikes, unit_id: int):
        """50 single spikes of the unit on its peak channel: those saved by the sorting analyzer when it has
        them (under a second), else read from the raw AP file (several seconds). None when neither is available."""
        unit = data.units[data.units["unit_id"] == unit_id]
        if unit.empty or pd.isna(unit.iloc[0].get("peak_channel")):
            return None
        channel = int(unit.iloc[0]["peak_channel"])
        row = self._probe_row(mouse, date, probe)
        folder = result_path(row["session_dir"], "sorting_analyzer", probe) if row is not None else None
        if folder is not None and (folder / "extensions" / "waveforms" / "waveforms.npy").is_file():
            try:
                if "analyzer_units" not in data.cache:
                    data.cache["analyzer_units"] = neural.analyzer_waveform_units(str(folder))
                # Units are numbered as in Kilosort, which is also the analyzer's unit index.
                saved = neural.analyzer_waveforms(str(folder), data.cache["analyzer_units"], int(unit_id), channel, seed=int(unit_id))
                if saved is not None:
                    return saved
            except Exception:
                pass
        cbin = self.raw_cbin(mouse, date, probe)
        if cbin is None:
            return None
        key = ("waveforms", str(cbin), int(unit_id))
        if key not in data.cache:
            a, b = data.clock
            spike_s = (data.unit_times(unit_id) - b) / a
            try:
                data.cache[key] = neural.raw_waveforms(str(cbin), spike_s, int(unit.iloc[0]["peak_channel"]), seed=int(unit_id))
            except Exception:
                data.cache[key] = None
        return data.cache[key]

    def rms(self, mouse: str, date: str, probe: str) -> dict | None:
        """RMS of the AP band over time per channel (the saved IBL QC), as a heatmap."""
        row = self._probe_row(mouse, date, probe)
        if row is None:
            return None
        folder = result_path(row["session_dir"], "alf", probe)
        files = [folder / f"_iblqc_ephysTimeRmsAP.{suffix}.npy" for suffix in ("rms", "timestamps")]
        if not all(path.is_file() for path in files):
            raise FileNotFoundError("Saved RMS (_iblqc_ephysTimeRmsAP) is not available for this probe")
        signature = tuple((path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in files)
        times, values = prepare_display_rms(*load_saved_rms(str(folder), signature))
        # Same fixed margins and colour bar for both figures, so their plot areas are exactly the same size.
        layout = {"margin": {"l": 62, "r": 78, "t": 10, "b": 40, "autoexpand": False}, "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
                  "font": {"color": "#263548"}, "title": {"text": ""}, "height": None}
        figure = raw_qc_heatmap(times, values, "", "Time (s)", "µV RMS")
        figure.update_traces(colorbar={"title": {"text": ""}, "thickness": 10, "ticksuffix": " µV", "len": 1, "x": 1.02, "xanchor": "left"})
        # Both figures share one depth axis along the probe (µm from the tip): channel n sits at n × 10 µm
        # (two channels per 20 µm row), so a unit's depth lines up with the RMS of its channels.
        top_um = float(values.shape[0] * 10)
        channels = np.arange(values.shape[0])
        figure.update_traces(y=channels * 10.0, customdata=np.repeat(channels[:, None], values.shape[1], axis=1),
                             hovertemplate="Channel %{customdata} · %{y:.0f} µm<br>%{x:.0f} s · %{z:.1f} µV<extra></extra>")
        figure.update_layout(**layout)
        figure.update_yaxes(title_text="Depth (µm)", range=[-10, top_um], showgrid=False)
        units_figure, units_error = None, None
        try:
            spikes = self.probe_spikes(mouse, date, probe)
            rates = neural.unit_rates_over_time(spikes, float(times[-1]) if len(times) else None) if spikes is not None else None
            if rates is None:
                units_error = "No good units in the spikepack."
        except (FileNotFoundError, OSError, KeyError, ValueError) as error:
            rates, units_error = None, str(error)
        if rates is not None:
            # One row per 20 µm of probe over its whole length; a unit paints ±20 µm around its depth, and where
            # units overlap the most active one shows. Rows with no good unit stay empty (light grey).
            step = 20.0
            depths_grid = np.arange(0.0, top_um, step) + step / 2
            smooth = np.maximum(rates["smooth"], 0.0)
            grid = np.full((len(depths_grid), smooth.shape[1]), np.nan)
            names = np.full(len(depths_grid), "", dtype=object)
            for row_index, (unit, region, depth) in enumerate(zip(rates["unit_ids"], rates["regions"], rates["depths"])):
                if not np.isfinite(depth):
                    continue
                rows = np.flatnonzero(np.abs(depths_grid - depth) <= step)
                grid[rows] = np.fmax(grid[rows], smooth[row_index])
                for r in rows:
                    names[r] = f"{names[r]}, #{unit}" if names[r] else f"#{unit} · {region}"
            labels = [f"{name} · {d:.0f} µm" if name else f"{d:.0f} µm" for name, d in zip(names, depths_grid)]
            shown = grid[np.isfinite(grid)]
            top_hz = float(np.percentile(shown, 99.5)) if shown.size else 10.0
            units_figure = go.Figure(go.Heatmap(
                x=rates["times"], y=depths_grid, z=np.log10(np.maximum(grid, 0.1)),
                customdata=np.repeat(np.array(labels, dtype=object)[:, None], len(rates["times"]), axis=1),
                text=np.round(grid, 1), zmin=-1, zmax=float(np.log10(max(top_hz, 1.0))),
                colorbar={"title": {"text": ""}, "thickness": 10, "len": 1, "x": 1.02, "xanchor": "left", "tickvals": [-1, 0, 1, 2], "ticktext": ["0.1 Hz", "1 Hz", "10 Hz", "100 Hz"]},
                colorscale="Viridis", hoverongaps=False,
                hovertemplate="%{customdata}<br>%{x:.0f} s · %{text} Hz<extra></extra>"))
            units_figure.update_layout(**{**layout, "plot_bgcolor": "#e9edf2"})
            units_figure.update_yaxes(title_text="Depth (µm)", range=[-10, top_um], showgrid=False)
            units_figure.update_xaxes(title_text="Time (s)", range=[0, float(times[-1]) if len(times) else None])
        return {"figure": figure_json(figure), "units_figure": figure_json(units_figure) if units_figure is not None else None,
                "units_error": units_error}

    def raw_cbin(self, mouse: str, date: str, probe: str) -> Path | None:
        row = self._probe_row(mouse, date, probe)
        if row is None:
            return None
        folder = casefold_path(Path(row["session_dir"]), "rec", probe)
        found = sorted(folder.glob("*.ap.cbin")) if folder.is_dir() else []
        if not found:
            raise FileNotFoundError("No raw AP recording (rec/<probe>/*.ap.cbin) for this probe")
        return found[0]

    def raw_snippet(self, mouse: str, date: str, probe: str, start_s: float, columns: int = neural.RAW_COLUMNS) -> tuple[bytes, dict] | None:
        cbin = self.raw_cbin(mouse, date, probe)
        if cbin is None:
            return None
        columns = int(min(max(columns, 200), 3000))
        key = (str(cbin), round(float(start_s), 2), columns)
        cached = self._raw_cache.get(key)
        if cached is None:
            cached = neural.raw_snippet_png(str(cbin), start_s, columns=columns)
            self._raw_cache[key] = cached
            while len(self._raw_cache) > 24:
                self._raw_cache.pop(next(iter(self._raw_cache)))
        return cached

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
        data = ephys.load_probe_analysis(
            str(path), analysis_signature(path, row["session_dir"], probe), row["source"],
            row["session_dir"], probe, arrivals, include_activity=include_activity,
        )
        units = data["units"]
        channels = data["channels"]
        labels = units["bombcell_label"].astype(str).value_counts().to_dict() if not units.empty else {}
        quality = ephys.build_qc_figure(units) if not units.empty else None
        selectivity = ephys.build_qc_selectivity_figure(units) if not units.empty else None
        activity = ephys.build_activity_heatmap(data["activity_heatmap"], height=430) if data.get("activity_heatmap") is not None else None
        peri = ephys.build_peri_bout_figure(data["peri_bout"], height=430) if data.get("peri_bout") is not None else None
        segments, profile_good, region_summary = prepare_profile(channels, units)
        available = [name for name in PROFILE_METRICS if name in profile_good and pd.to_numeric(profile_good[name], errors="coerce").notna().any()]
        metric = profile_metric if profile_metric in available or profile_metric == "good_units" else (available[0] if available else "good_units")
        profile = build_profile_figure(segments, profile_good, ephys.brain_region_color, metric=metric, region_summary=region_summary)
        columns = [column for column in ["unit_id", "bombcell_label", "brain_region", "depth_um", "num_spikes", "firing_rate", "snr", "presence_ratio", "rp_contamination", "amplitude_median", "drift_ptp"] if column in units]
        unit_rows = units[columns].replace({np.nan: None}).head(500).to_dict("records")
        raw_qc = None
        raw_qc_error = None
        rms_folder = result_path(row["session_dir"], "alf", probe)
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
