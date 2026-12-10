"""Neuropixels probe analysis: loading, region colours and Plotly figures.

Pure functions with no UI framework, used by the FastAPI backend.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import time
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter1d

from dashboard.plots.behavior_figures import NAVY, PANEL_BG, style_detail_figure

MUTED = "#748091"
# Allen CCF coordinates of Bregma, ordered ML, AP, DV, in micrometres.
ALLEN_BREGMA_MLAPDV_UM = np.array([5739.0, 5400.0, 332.0])
BOMBCELL_CONFIG = Path(os.getenv(
    "APP_BOMBCELL_CONFIG", str(Path.home() / "Documents" / "ephys" / "pipeline" / "config.py")
))


def source_signature(path: Path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def attach_ephys_to_replay(payload, probe_activity_items):
    payload = dict(payload)
    payload["probeActivities"] = []
    for item in probe_activity_items:
        regional_activity = item.get("regional_activity")
        alignment = item.get("alignment") or {}
        probe_name = item.get("probe", "probe")
        probe_payload = {
            "probe": probe_name,
            "alignment": {
                "available": bool(alignment),
                "qcPass": bool(alignment.get("qc_pass", False)),
                "residualMs": None,
            },
            "time": [],
            "regions": {},
            "regionColors": {},
            "firingRates": {},
            "unitCounts": {},
        }
        residual = float(alignment.get("residual_median_abs_s", np.nan))
        if np.isfinite(residual):
            probe_payload["alignment"]["residualMs"] = round(1000 * residual, 3)
        if regional_activity:
            absolute_time = np.asarray(regional_activity.get("time_s", []), dtype=float)
            relative_time = absolute_time - float(payload.get("timeOrigin", 0.0))
            keep = np.isfinite(relative_time) & (relative_time >= 0) & (relative_time <= payload["duration"])
            if np.any(keep):
                probe_payload["time"] = np.round(relative_time[keep], 3).tolist()
                probe_payload["regions"] = {
                    region: np.round(np.asarray(values, dtype=float)[keep], 3).tolist()
                    for region, values in regional_activity.get("regions", {}).items()
                }
                probe_payload["regionColors"] = {
                    region: brain_region_color(region)
                    for region in probe_payload["regions"]
                }
                probe_payload["firingRates"] = {
                    region: np.round(np.asarray(values, dtype=float)[keep], 3).tolist()
                    for region, values in regional_activity.get("firing_rates", {}).items()
                }
                probe_payload["unitCounts"] = regional_activity.get("unit_counts", {})
        payload["probeActivities"].append(probe_payload)
    return payload


def casefold_child(parent: Path, child_name: str):
    """Resolve one filesystem child without assuming filename capitalization."""
    parent = Path(parent)
    direct = parent / child_name
    if direct.exists() or not parent.is_dir():
        return direct
    wanted = child_name.casefold()
    try:
        return next(
            child for child in parent.iterdir()
            if child.name.casefold() == wanted
        )
    except (StopIteration, OSError):
        return direct


def casefold_path(base: Path, *parts):
    resolved = Path(base)
    for part in parts:
        resolved = casefold_child(resolved, str(part))
    return resolved


# Spike-sorting results reprocessed with the corrected pipeline (band-pass before DREDge) are published
# under ephys/<mouse>/<date>/; histology, auto-alignment and raw recordings stay in coregistration_db.
RESULTS_ROOT = Path(os.getenv("APP_EPHYS_RESULTS_ROOT", r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\ephys"))
RESULT_KINDS = {"alf", "bombcell", "spikepack", "sorting_analyzer", "ks", "motion", "shift"}
HISTOLOGY_FILES = {"channel_locations.json", "xyz_picks.json", "prev_alignments.json"}
# From this date until the reprocessing, the pipeline gave the analyzer the unfiltered signal: unit
# channels, depths, waveforms, amplitudes, Bombcell labels and the saved RMS of those results are wrong.
UNFILTERED_SINCE = datetime(2026, 9, 17)


@lru_cache(maxsize=1024)
def _results_session_dir(session_dir: str, probe: str, minute: int) -> Path:
    del minute  # re-checked once a minute, so a probe switches over soon after its reprocessing lands
    original = Path(session_dir)
    reprocessed = RESULTS_ROOT / original.parent.name / original.name
    try:
        if (casefold_path(reprocessed, "alf", probe, "spikes.times.npy").is_file()
                and casefold_path(reprocessed, "bombcell", probe, "bombcell_labels.csv").is_file()):
            return reprocessed
    except OSError:
        pass
    return original


def results_session_dir(session_dir, probe: str) -> Path:
    """Session folder holding this probe's spike-sorting results: ephys/ once reprocessed, else coregistration_db."""
    return _results_session_dir(str(session_dir), str(probe).split(".")[0].casefold(), int(time.time() // 60))


def result_path(session_dir, kind: str, probe: str, *rest) -> Path:
    """casefold_path for a probe's results (alf, bombcell, spikepack, ...), taken from the reprocessed results
    when they exist. Histology files in alf/ (channel locations, picks, previous alignments) stay where they are."""
    if kind in RESULT_KINDS and not (kind == "alf" and rest and str(rest[-1]) in HISTOLOGY_FILES):
        return casefold_path(results_session_dir(session_dir, probe), kind, probe, *rest)
    return casefold_path(Path(session_dir), kind, probe, *rest)


def results_sorted_at(session_dir, probe: str) -> str | None:
    """Date (YYYY-MM-DD) the probe's spike-sorting results in use were written, from alf/spikes.times.npy."""
    try:
        stamp = result_path(session_dir, "alf", probe, "spikes.times.npy").stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d")


def results_status(session_dir, probe: str) -> str:
    """reprocessed (ephys/), original (sorted before the unfiltered-analyzer bug), outdated, or missing."""
    base = results_session_dir(session_dir, probe)
    if base != Path(session_dir):
        return "reprocessed"
    spikes = casefold_path(Path(session_dir), "alf", probe, "spikes.times.npy")
    try:
        written = datetime.fromtimestamp(spikes.stat().st_mtime)
    except OSError:
        return "missing"
    return "outdated" if written >= UNFILTERED_SINCE else "original"


def load_probe_tracks(track_rows, signature):
    del signature
    tracks = []
    for row in track_rows:
        track_path = Path(row["path"])
        if row["source"] == "IBL adjusted":
            with track_path.open(encoding="utf-8") as locations_file:
                channel_locations = json.load(locations_file)
            channel_rows = []
            for channel_name, location in channel_locations.items():
                if not channel_name.startswith("channel_") or not isinstance(location, dict):
                    continue
                xyz = [location.get(axis) for axis in ("x", "y", "z")]
                if any(value is None for value in xyz):
                    continue
                channel_rows.append(
                    {
                        "axial": float(location.get("axial", len(channel_rows))),
                        "ml": float(xyz[0]),
                        "ap": float(xyz[1]),
                        "dv": float(xyz[2]),
                    }
                )
            if len(channel_rows) < 2:
                continue
            channels = pd.DataFrame(channel_rows).groupby("axial", as_index=False).mean()
            xyz_um = channels[["ml", "ap", "dv"]].to_numpy(dtype=float)
            ccf_mlapdv = ALLEN_BREGMA_MLAPDV_UM + xyz_um * np.array([1.0, -1.0, -1.0])
            coordinates = ccf_mlapdv[:, [1, 2, 0]]
            regions = sorted(
                {
                    str(location.get("brain_region"))
                    for channel_name, location in channel_locations.items()
                    if channel_name.startswith("channel_")
                    and isinstance(location, dict)
                    and location.get("brain_region")
                }
            )
        else:
            coordinates = np.asarray(np.load(track_path), dtype=float)
            if coordinates.ndim != 2 or coordinates.shape[1] != 3 or len(coordinates) < 2:
                continue
            regions = []
            regions_path = track_path.with_suffix(".csv")
            if regions_path.exists():
                region_table = pd.read_csv(regions_path)
                if "Region acronym" in region_table.columns:
                    regions = sorted(region_table["Region acronym"].dropna().astype(str).unique())

        session_dir = Path(row["session_dir"])
        labels_path = result_path(
            session_dir, "bombcell", row["probe"], "bombcell_labels.csv"
        )
        total_units = 0
        good_units = 0
        if labels_path.exists():
            labels = pd.read_csv(labels_path, index_col=0)
            total_units = len(labels)
            if "bombcell_label" in labels.columns:
                good_units = int((labels["bombcell_label"] == "good").sum())

        tracks.append(
            {
                **row,
                "coordinates": coordinates,
                "regions": regions,
                "total_units": total_units,
                "good_units": good_units,
            }
        )
    return tracks


def load_probe_analysis(
    locations_path: str,
    signature,
    source="IBL adjusted",
    session_path=None,
    probe_name=None,
    on_site_arrival_times=(),
    include_activity=True,
):
    del signature
    locations_path = Path(locations_path)
    if source == "IBL adjusted":
        # The channel table in use is alf/<probe>/channel_locations.json or, for the auto-alignment and
        # the shifted manual one, auto_alignment/<probe>/...: the clusters always live in alf/<probe>.
        session_dir = locations_path.parents[2]
        probe = locations_path.parent.name
        probe_dir = result_path(session_dir, "alf", probe)
        with locations_path.open(encoding="utf-8") as locations_file:
            channel_locations = json.load(locations_file)
    else:
        session_dir = Path(session_path)
        probe = probe_name
        probe_dir = result_path(session_dir, "alf", probe)
        channel_locations = {}
    channel_records = []
    for channel_name, location in channel_locations.items():
        suffix = channel_name.rsplit("_", 1)[-1]
        if not suffix.isdigit() or not isinstance(location, dict):
            continue
        channel_records.append(
            {
                "channel_id": int(suffix),
                "depth_um": float(location.get("axial", np.nan)),
                "brain_region": str(location.get("brain_region", "Unknown")),
            }
        )
    if channel_records:
        channels = pd.DataFrame(channel_records).drop_duplicates("channel_id").set_index("channel_id")
    else:
        channels = pd.DataFrame(columns=["depth_um", "brain_region"])

    metrics_path = casefold_path(probe_dir, "clusters.metrics.csv")
    channels_path = casefold_path(probe_dir, "clusters.channels.npy")
    labels_path = result_path(session_dir, "bombcell", probe, "bombcell_labels.csv")

    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    peak_channels = np.load(channels_path) if channels_path.exists() else np.array([], dtype=int)
    labels = pd.read_csv(labels_path, index_col=0) if labels_path.exists() else pd.DataFrame()
    if not labels.empty:
        labels.index = labels.index.astype(int)

    unit_count = max(len(peak_channels), len(labels), len(metrics))
    units = pd.DataFrame({"unit_id": np.arange(unit_count, dtype=int)})
    if len(peak_channels):
        peak_channel_by_unit = pd.Series(np.asarray(peak_channels, dtype=int))
        units["peak_channel"] = units["unit_id"].map(peak_channel_by_unit)
        units["depth_um"] = units["peak_channel"].map(channels["depth_um"])
        units["brain_region"] = units["peak_channel"].map(channels["brain_region"])
    else:
        units["depth_um"] = np.nan
        units["brain_region"] = "Unknown"

    if "bombcell_label" in labels.columns:
        units["bombcell_label"] = units["unit_id"].map(labels["bombcell_label"])
    else:
        units["bombcell_label"] = "unlabelled"

    metric_columns = [
        "cluster_id",
        "num_spikes",
        "firing_rate",
        "presence_ratio",
        "snr",
        "rp_contamination",
        "amplitude_cutoff",
        "amplitude_median",
        "drift_ptp",
    ]
    available = [column for column in metric_columns if column in metrics.columns]
    if "cluster_id" in available:
        units = units.merge(metrics[available], left_on="unit_id", right_on="cluster_id", how="left")
        units = units.drop(columns="cluster_id")

    for column in metric_columns[1:]:
        if column not in units.columns:
            units[column] = np.nan

    units["bombcell_label"] = units["bombcell_label"].fillna("unlabelled")
    units["brain_region"] = units["brain_region"].fillna("Unknown")

    alignment_path = result_path(session_dir, "shift", probe, "alignment_affine.json")
    alignment = {}
    if alignment_path.exists():
        with alignment_path.open(encoding="utf-8") as alignment_file:
            alignment = json.load(alignment_file)
    clock_a = float(alignment.get("a", 1.0))
    clock_b = float(alignment.get("b", 0.0))

    spike_depths_path = casefold_path(probe_dir, "spikes.depths.npy")
    spikepack_path = result_path(session_dir, "spikepack", f"{probe}.zarr")
    if not spikepack_path.is_dir():
        raise FileNotFoundError(f"Spikepack unavailable: {spikepack_path}")
    from spikepack import read_zarr
    packed_spikes = read_zarr(spikepack_path)
    if "labels" not in packed_spikes:
        raise ValueError(f"Spikepack has no cluster labels: {spikepack_path}")
    duration_s = np.nan
    activity_heatmap = None
    peri_bout = None
    regional_activity = None
    if len(packed_spikes["times"]):
        spike_times = packed_spikes["times"]
        if len(spike_times) > 1:
            start_s = float(spike_times[0])
            stop_s = float(spike_times[-1])
            duration_s = stop_s - start_s
            behavior_start_s = clock_a * start_s + clock_b
            behavior_stop_s = clock_a * stop_s + clock_b
            if len(packed_spikes["labels"]):
                spike_clusters = packed_spikes["labels"]
                spike_count = min(len(spike_times), len(spike_clusters))
                # Bound temporary allocations even for recordings with millions of spikes.
                computed_spike_counts = np.zeros(len(units), dtype=float)
                needs_spike_counts = (
                    pd.to_numeric(units["num_spikes"], errors="coerce").isna().any()
                    or pd.to_numeric(units["firing_rate"], errors="coerce").isna().any()
                )
                for chunk_start in range(0, spike_count if needs_spike_counts else 0, 1_000_000):
                    cluster_values = np.asarray(
                        spike_clusters[chunk_start:min(chunk_start + 1_000_000, spike_count)],
                        dtype=int,
                    )
                    valid_cluster_values = cluster_values[
                        (cluster_values >= 0) & (cluster_values < len(units))
                    ]
                    computed_spike_counts += np.bincount(
                        valid_cluster_values, minlength=len(units)
                    )[:len(units)]
                units["num_spikes"] = pd.to_numeric(
                    units["num_spikes"], errors="coerce"
                ).fillna(pd.Series(computed_spike_counts, index=units.index))
                if duration_s > 0:
                    computed_firing_rates = computed_spike_counts / duration_s
                    units["firing_rate"] = pd.to_numeric(
                        units["firing_rate"], errors="coerce"
                    ).fillna(pd.Series(computed_firing_rates, index=units.index))
                good_unit_table = units[units["bombcell_label"] == "good"].copy()
                good_unit_table = good_unit_table.dropna(subset=["peak_channel"])
                good_unit_table = good_unit_table.sort_values("depth_um", na_position="last")
                good_cluster_ids = good_unit_table["unit_id"].to_numpy(dtype=int)
                if include_activity and len(good_cluster_ids) and spike_count:
                    channel_count = 384
                    time_edges = np.linspace(behavior_start_s, behavior_stop_s, 301)
                    counts = np.zeros((channel_count, len(time_edges) - 1), dtype=float)
                    cluster_lookup = np.full(int(good_cluster_ids.max()) + 1, -1, dtype=int)
                    cluster_lookup[good_cluster_ids] = good_unit_table["peak_channel"].to_numpy(dtype=int)
                    unit_rank_lookup = np.full(len(cluster_lookup), -1, dtype=int)
                    unit_rank_lookup[good_cluster_ids] = np.arange(len(good_cluster_ids))

                    replay_region_counts = good_unit_table["brain_region"].astype(str).value_counts()
                    replay_regions = [
                        region for region, count in replay_region_counts.items()
                        if region.lower() != "unknown" and count >= 10
                    ]
                    regional_bin_s = 0.10
                    regional_edges = np.arange(
                        np.floor(behavior_start_s / regional_bin_s) * regional_bin_s,
                        behavior_stop_s + 2 * regional_bin_s,
                        regional_bin_s,
                    )
                    regional_counts = np.zeros(
                        (len(replay_regions), max(0, len(regional_edges) - 1)), dtype=np.float32
                    )
                    regional_cluster_lookup = np.full(len(cluster_lookup), -1, dtype=int)
                    replay_region_codes = {region: index for index, region in enumerate(replay_regions)}
                    for cluster_id, region in zip(
                        good_cluster_ids, good_unit_table["brain_region"].astype(str)
                    ):
                        if region in replay_region_codes:
                            regional_cluster_lookup[cluster_id] = replay_region_codes[region]

                    chunk_size = 1_000_000
                    for chunk_start in range(0, spike_count, chunk_size):
                        chunk_stop = min(chunk_start + chunk_size, spike_count)
                        chunk_times = (
                            clock_a * np.asarray(spike_times[chunk_start:chunk_stop], dtype=float)
                            + clock_b
                        )
                        chunk_clusters = np.asarray(
                            spike_clusters[chunk_start:chunk_stop], dtype=int
                        )
                        valid = (
                            np.isfinite(chunk_times)
                            & (chunk_clusters >= 0)
                            & (chunk_clusters < len(cluster_lookup))
                        )
                        if len(replay_regions):
                            region_rows = np.full(len(chunk_clusters), -1, dtype=int)
                            region_rows[valid] = regional_cluster_lookup[chunk_clusters[valid]]
                            regional_bins = np.searchsorted(
                                regional_edges, chunk_times, side="right"
                            ) - 1
                            regional_valid = (
                                valid
                                & (region_rows >= 0)
                                & (regional_bins >= 0)
                                & (regional_bins < regional_counts.shape[1])
                            )
                            regional_counts += np.bincount(
                                region_rows[regional_valid] * regional_counts.shape[1]
                                + regional_bins[regional_valid],
                                minlength=regional_counts.size,
                            ).reshape(regional_counts.shape)
                        rows = np.full(len(chunk_clusters), -1, dtype=int)
                        rows[valid] = cluster_lookup[chunk_clusters[valid]]
                        time_bins = np.searchsorted(time_edges, chunk_times, side="right") - 1
                        valid &= (
                            (rows >= 0)
                            & (rows < channel_count)
                            & (time_bins >= 0)
                            & (time_bins < counts.shape[1])
                        )
                        counts += np.bincount(
                            rows[valid] * counts.shape[1] + time_bins[valid],
                            minlength=counts.size,
                        ).reshape(counts.shape)

                    if len(replay_regions):
                        region_rates = regional_counts / regional_bin_s
                        for region_index, region in enumerate(replay_regions):
                            region_rates[region_index] /= max(1, int(replay_region_counts[region]))
                        region_rates = gaussian_filter1d(region_rates, sigma=1.15, axis=1)
                        absolute_region_rates = region_rates.copy()
                        region_means = region_rates.mean(axis=1, keepdims=True)
                        region_stds = region_rates.std(axis=1, keepdims=True)
                        region_stds[region_stds < 1e-9] = 1.0
                        region_rates = np.clip(
                            (region_rates - region_means) / region_stds, -4.0, 4.0
                        )
                        regional_activity = {
                            "time_s": (regional_edges[:-1] + regional_edges[1:]) / 2,
                            "regions": {
                                region: region_rates[index]
                                for index, region in enumerate(replay_regions)
                            },
                            "firing_rates": {
                                region: absolute_region_rates[index]
                                for index, region in enumerate(replay_regions)
                            },
                            "unit_counts": {
                                region: int(replay_region_counts[region])
                                for region in replay_regions
                            },
                            "probe": probe,
                            "scale": "z-score",
                        }
                    bin_width_s = float(np.diff(time_edges).mean())
                    rates = gaussian_filter1d(counts / bin_width_s, sigma=0.65, axis=1)
                    low = np.percentile(rates, 10, axis=1, keepdims=True)
                    high = np.percentile(rates, 99, axis=1, keepdims=True)
                    scale = high - low
                    scale[scale <= 0] = 1
                    relative_activity = np.clip((rates - low) / scale, 0, 1)
                    channel_metadata = channels.reindex(np.arange(channel_count))
                    good_per_channel = good_unit_table["peak_channel"].value_counts()
                    labels_for_hover = []
                    for channel_id in range(channel_count):
                        metadata = channel_metadata.loc[channel_id]
                        depth_value = metadata.get("depth_um", np.nan)
                        depth = f"{depth_value:.0f} µm" if pd.notna(depth_value) else "depth n/a"
                        region = metadata.get("brain_region", "Unknown")
                        unit_count = int(good_per_channel.get(channel_id, 0))
                        labels_for_hover.append(
                            f"Channel {channel_id} · {region} · {depth} · {unit_count} good units"
                        )
                    activity_heatmap = {
                        "time_min": ((time_edges[:-1] + time_edges[1:]) / 2) / 60,
                        "channel_labels": labels_for_hover,
                        "good_unit_count": len(good_unit_table),
                        "relative_activity": relative_activity,
                    }
                    arrival_times_array = np.asarray(on_site_arrival_times, dtype=float)
                    arrival_times_array = arrival_times_array[np.isfinite(arrival_times_array)]
                    peri_edges = np.linspace(-4, 8, 121)
                    peri_rates = []
                    region_names = good_unit_table["brain_region"].fillna("Unknown").astype(str)
                    region_counts = region_names.value_counts()
                    plotted_regions = [
                        region for region, count in region_counts.items()
                        if region.lower() != "unknown" and count >= 10
                    ]
                    cluster_region_lookup = np.full(len(cluster_lookup), -1, dtype=int)
                    region_code_by_name = {region: index for index, region in enumerate(plotted_regions)}
                    for cluster_id, region in zip(good_cluster_ids, region_names):
                        if region in region_code_by_name:
                            cluster_region_lookup[cluster_id] = region_code_by_name[region]
                    peri_region_rates = {region: [] for region in plotted_regions}
                    for arrival_time in arrival_times_array:
                        ephys_left = (arrival_time + peri_edges[0] - clock_b) / clock_a
                        ephys_right = (arrival_time + peri_edges[-1] - clock_b) / clock_a
                        left = int(np.searchsorted(spike_times, ephys_left))
                        right = int(np.searchsorted(spike_times, ephys_right))
                        local_times = (
                            clock_a * np.asarray(spike_times[left:right], dtype=float)
                            + clock_b
                            - arrival_time
                        )
                        local_clusters = np.asarray(spike_clusters[left:right], dtype=int)
                        local_valid = (
                            (local_clusters >= 0)
                            & (local_clusters < len(unit_rank_lookup))
                        )
                        local_good = np.zeros(len(local_clusters), dtype=bool)
                        local_good[local_valid] = unit_rank_lookup[local_clusters[local_valid]] >= 0
                        hist, _ = np.histogram(local_times[local_good], bins=peri_edges)
                        peri_rates.append(hist / (len(good_cluster_ids) * np.diff(peri_edges)))
                        local_region_codes = np.full(len(local_clusters), -1, dtype=int)
                        local_region_codes[local_valid] = cluster_region_lookup[local_clusters[local_valid]]
                        for region, region_code in region_code_by_name.items():
                            region_hist, _ = np.histogram(
                                local_times[local_region_codes == region_code], bins=peri_edges
                            )
                            peri_region_rates[region].append(
                                region_hist / (region_counts[region] * np.diff(peri_edges))
                            )
                    if peri_rates:
                        peri_rates = np.asarray(peri_rates)
                        peri_bout = {
                            "time_s": (peri_edges[:-1] + peri_edges[1:]) / 2,
                            "mean_hz": peri_rates.mean(axis=0),
                            "sem_hz": peri_rates.std(axis=0, ddof=1) / np.sqrt(len(peri_rates)),
                            "arrival_count": len(peri_rates),
                            "regions": {
                                region: np.asarray(region_rates).mean(axis=0)
                                for region, region_rates in peri_region_rates.items()
                                if region_rates
                            },
                        }
    return {
        "units": units,
        "channels": channels.reset_index(),
        "activity_heatmap": activity_heatmap,
        "peri_bout": peri_bout,
        "regional_activity": regional_activity,
        "duration_s": duration_s,
        "alignment": alignment,
    }


def load_obj_mesh(mesh_path: str, signature):
    del signature
    vertices = []
    faces = []
    with Path(mesh_path).open("r", encoding="utf-8") as mesh_file:
        for line in mesh_file:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:4]])
            elif line.startswith("f "):
                indices = [int(value.split("/", 1)[0]) - 1 for value in line.split()[1:]]
                for index in range(1, len(indices) - 1):
                    faces.append([indices[0], indices[index], indices[index + 1]])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def build_replay_atlas_slices(annotation_path, annotation_signature, structures_path, structures_signature, region_names, default_ap_frame):
    del annotation_signature, structures_signature
    structures = pd.read_csv(structures_path)
    acronym_rows = {str(row.acronym).lower(): row for row in structures.itertuples(index=False)}
    region_ids = {}
    for region in region_names:
        row = acronym_rows.get(str(region).lower())
        if row is None:
            continue
        token = f"/{int(row.id)}/"
        region_ids[region] = structures.loc[
            structures["structure_id_path"].astype(str).str.contains(token, regex=False), "id"
        ].astype(int).to_numpy()
    def png_url(image):
        output = BytesIO()
        image.save(output, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")

    atlas = Image.open(annotation_path)
    frame_indices = np.linspace(40, atlas.n_frames - 41, 29, dtype=int)
    slices = []
    for frame_index in frame_indices:
        atlas.seek(int(frame_index))
        labels = np.asarray(atlas).astype(np.int64)
        inside = labels > 0
        edges = inside & (
            (labels != np.roll(labels, 1, axis=0)) | (labels != np.roll(labels, 1, axis=1))
        )
        rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
        rgba[..., :3] = [17, 27, 42]
        rgba[..., 3] = np.where(inside, 218, 0)
        rgba[edges, :3] = [91, 111, 133]
        rgba[edges, 3] = 150
        base_image = Image.fromarray(rgba, "RGBA").resize((274, 192), Image.Resampling.NEAREST)
        masks = {}
        for region, ids in region_ids.items():
            mask = np.isin(labels, ids)
            if not mask.any():
                continue
            color = brain_region_color(region).lstrip("#")
            rgb = tuple(int(color[offset:offset + 2], 16) for offset in (0, 2, 4))
            region_rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
            region_rgba[..., :3] = rgb
            region_rgba[..., 3] = np.where(mask, 235, 0)
            masks[region] = png_url(
                Image.fromarray(region_rgba, "RGBA").resize((274, 192), Image.Resampling.NEAREST)
            )
        slices.append({"index": int(frame_index), "base": png_url(base_image), "masks": masks})
    atlas.close()
    default_slice = int(np.argmin(np.abs(frame_indices - float(default_ap_frame))))
    return {
        "slices": slices, "plane": "coronal", "resolutionUm": 25,
        "defaultSlice": default_slice,
    }


def fit_straight_probe(coordinates):
    """Fit a 3D line by total least squares and retain the observed extent."""
    center = coordinates.mean(axis=0)
    _, _, axes = np.linalg.svd(coordinates - center, full_matrices=False)
    direction = axes[0]
    projections = (coordinates - center) @ direction
    fitted = np.vstack(
        [
            center + projections.min() * direction,
            center + projections.max() * direction,
        ]
    )
    if np.linalg.norm(fitted[0] - coordinates[0]) > np.linalg.norm(fitted[1] - coordinates[0]):
        fitted = fitted[::-1]
    residuals = np.linalg.norm(
        coordinates - (center + np.outer(projections, direction)),
        axis=1,
    )
    return fitted, float(np.sqrt(np.mean(residuals**2)))


SESSION_PALETTE = [
    "#2563EB",  # blue
    "#F05A3C",  # vermilion
    "#00A878",  # emerald
    "#C13CE2",  # magenta
    "#00B8D9",  # cyan
    "#E23D6F",  # raspberry
    "#6D4AFF",  # violet
    "#78C800",  # lime
    "#FF7A1A",  # orange
    "#007F8B",  # deep teal
    "#D72D2D",  # red
    "#3F51B5",  # indigo
    "#00C16A",  # green
    "#F238A0",  # pink
    "#1687E8",  # sky blue
    "#8E35B5",  # purple
    "#D58B00",  # amber
    "#00A6A6",  # turquoise
    "#B64B63",  # muted crimson
    "#5746A8",  # deep violet
]


BRAIN_REGION_PALETTE = [
    "#D17A3F", "#4C8DAE", "#9A6BC4", "#5E9B76", "#C05F78",
    "#8A7B45", "#5577B7", "#A65E9A", "#668E8A", "#B56D54",
    "#7E8DB5", "#B07C9A", "#739A86", "#B58A5C", "#6F91A1",
    "#9B7A62", "#7D6FA8", "#A56F72",
]


BRAIN_REGION_COLORS = {
    "mos2/3": "#4C8DAE",
    "mos5": "#9A6BC4",
    "mos6a": "#5E9B76",
    "mop6a": "#D17A3F",
    "cp": "#5577B7",
    "orbvl5": "#C05F78",
    "orbvl2/3": "#668E8A",
    "orbvl6a": "#B56D54",
    "orbm6b": "#A65E9A",
    "pl6a": "#8A7B45",
    "frp6a": "#7E8DB5",
    "aon": "#B07C9A",
    "dp": "#739A86",
    "fa": "#B58A5C",
}


def brain_region_color(region):
    """Stable color for one brain-area acronym across every ephys view."""
    key = str(region).strip().casefold()
    if key in BRAIN_REGION_COLORS:
        return BRAIN_REGION_COLORS[key]
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    index = int.from_bytes(digest, "big")
    return BRAIN_REGION_PALETTE[index % len(BRAIN_REGION_PALETTE)]


def session_color(session):
    return SESSION_PALETTE[pd.Timestamp(session).toordinal() % len(SESSION_PALETTE)]


def clip_line_to_brain(fitted, annotation_image, frame_cache, resolution_um=25.0):
    # The tip is the deepest endpoint. Extend only toward the dorsal entry,
    # then retain the annotated interval containing (or nearest to) the tip.
    tip_index = int(np.argmax(fitted[:, 1]))
    tip = fitted[tip_index]
    shaft_end = fitted[1 - tip_index]
    direction = shaft_end - tip
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0:
        return fitted, shaft_end
    direction /= norm
    distances = np.linspace(0, norm + 5000, 501)
    samples = tip + distances[:, None] * direction
    indices = np.rint(samples / resolution_um).astype(int)
    shape = (annotation_image.n_frames, annotation_image.height, annotation_image.width)
    in_bounds = np.all((indices >= 0) & (indices < np.asarray(shape)), axis=1)
    inside = np.zeros(len(samples), dtype=bool)
    for ap_index in np.unique(indices[in_bounds, 0]):
        ap_index = int(ap_index)
        if ap_index not in frame_cache:
            annotation_image.seek(ap_index)
            frame_cache[ap_index] = np.asarray(annotation_image).copy()
        rows = np.flatnonzero(in_bounds & (indices[:, 0] == ap_index))
        inside[rows] = frame_cache[ap_index][indices[rows, 1], indices[rows, 2]] > 0

    inside_indices = np.flatnonzero(inside)
    if len(inside_indices) < 2:
        return fitted, fitted[1]
    breaks = np.flatnonzero(np.diff(inside_indices) > 1) + 1
    runs = np.split(inside_indices, breaks)
    containing = [run for run in runs if run[0] == 0]
    selected_run = containing[0] if containing else min(runs, key=lambda run: run[0])
    clipped = np.vstack([samples[selected_run[0]], samples[selected_run[-1]]])
    entry = clipped[1]
    return clipped, entry


def build_probe_figure(
    tracks,
    brain_mesh,
    region_meshes=None,
    selected_session=None,
    selected_probe=None,
    annotation_path=None,
    height=520,
    annotation_signature=None,
):
    figure = go.Figure()
    vertices, faces = brain_mesh
    figure.add_trace(
        go.Mesh3d(
            x=vertices[:, 2],
            y=vertices[:, 0],
            z=vertices[:, 1],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            name="Allen mouse brain",
            color="#9AA9BD",
            opacity=0.10,
            flatshading=False,
            hoverinfo="skip",
            showlegend=False,
            lighting={
                "ambient": 0.72,
                "diffuse": 0.62,
                "fresnel": 0.18,
                "roughness": 0.72,
                "specular": 0.22,
            },
            lightposition={"x": 9000, "y": -12000, "z": 6000},
        )
    )

    region_styles = {
        "M2": {"color": "#F2C94C", "opacity": 0.07},
        "STR": {"color": "#2F80ED", "opacity": 0.05},
        "OFC": {"color": "#27AE60", "opacity": 0.08},
    }
    for region, mesh in (region_meshes or {}).items():
        region_vertices, region_faces = mesh
        style = region_styles.get(region, {"color": "#8B5CF6", "opacity": 0.28})
        figure.add_trace(
            go.Mesh3d(
                x=region_vertices[:, 2],
                y=region_vertices[:, 0],
                z=region_vertices[:, 1],
                i=region_faces[:, 0],
                j=region_faces[:, 1],
                k=region_faces[:, 2],
                name=region,
                color=style["color"],
                opacity=style["opacity"],
                flatshading=False,
                hovertemplate=f"<b>{region}</b><extra></extra>",
                showlegend=False,
                lighting={"ambient": 0.70, "diffuse": 0.65, "roughness": 0.70},
            )
        )

    sessions = sorted({track["date"] for track in tracks})
    session_colors = {session: session_color(session) for session in sessions}
    annotation_image = Image.open(annotation_path) if annotation_path else None
    frame_cache = {}
    for track in sorted(tracks, key=lambda item: (item["date"], item["probe"])):
        fitted, fit_rmse = fit_straight_probe(track["coordinates"])
        if annotation_image is not None:
            fitted, entry = clip_line_to_brain(fitted, annotation_image, frame_cache)
        else:
            entry = fitted[np.argmin(fitted[:, 1])]
        session = track["date"]
        probe = track["probe"]
        color = session_colors[session]
        is_selected = session == selected_session
        is_active_probe = is_selected and probe == selected_probe

        figure.add_trace(
            go.Scatter3d(
                x=fitted[:, 2],
                y=fitted[:, 0],
                z=fitted[:, 1],
                mode="lines",
                legendgroup=session,
                showlegend=False,
                hoverinfo="skip",
                opacity=0.72 if is_selected else 0.14,
                line={"color": color, "width": 10},
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=[entry[2]],
                y=[entry[0]],
                z=[entry[1]],
                mode="markers+text",
                legendgroup=session,
                showlegend=False,
                marker={
                    "color": color,
                    "size": 12 if is_selected else 3.5,
                    "symbol": "cross",
                    "opacity": 1.0 if is_selected else 0.62,
                    "line": {"color": "#FFFFFF", "width": 3 if is_selected else 1},
                },
                text=[probe if is_active_probe else ""],
                textposition="top center",
                textfont={"color": "#FFFFFF", "size": 13, "family": "Arial Black"},
                hovertemplate=f"<b>{session} · {probe}</b><br>Brain entry<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=fitted[:, 2],
                y=fitted[:, 0],
                z=fitted[:, 1],
                mode="lines",
                name=f"{session} · {probe}",
                legendgroup=session,
                legendgrouptitle_text=session,
                showlegend=False,
                line={
                    "color": color,
                    "width": 5,
                },
                opacity=1.0 if is_selected else 0.58,
                hovertemplate=(
                    f"<b>{session} · {probe}</b><br>"
                    f"Linear fit RMS: {fit_rmse:.1f} µm"
                    "<extra></extra>"
                ),
            )
        )

    if annotation_image is not None:
        annotation_image.close()

    figure.update_layout(
        height=height,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="#111B2A",
        plot_bgcolor="#111B2A",
        uirevision="allen-probe-scene-oblique-v6",
        showlegend=False,
        scene={
            "aspectmode": "data",
            "bgcolor": "#111B2A",
            "xaxis": {"visible": False, "showbackground": False},
            "yaxis": {"visible": False, "showbackground": False},
            "zaxis": {"visible": False, "showbackground": False, "autorange": "reversed"},
            "camera": {
                "eye": {"x": 1.145, "y": -0.417, "z": 0.792},
                "up": {"x": 0, "y": 0, "z": 1},
            },
            "dragmode": "turntable",
        },
    )
    return figure


def build_activity_heatmap(activity_heatmap, bout_start_times=None, height=520):
    values = activity_heatmap["relative_activity"]
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.89, 0.11],
        vertical_spacing=0.045,
    )
    figure.add_trace(
        go.Heatmap(
            x=activity_heatmap["time_min"],
            y=np.arange(values.shape[0]),
            z=values,
            colorscale=[
                [0.0, "#111B2A"],
                [0.06, "#111B2A"],
                [0.25, "#3B0F70"],
                [0.52, "#8C2981"],
                [0.76, "#DE4968"],
                [0.90, "#FE9F6D"],
                [1.0, "#FCFDBF"],
            ],
            zmin=0,
            zmax=1,
            colorbar={
                "title": "activity",
                "thickness": 11,
                "outlinewidth": 0,
                "len": 0.80,
                "y": 0.59,
            },
            zsmooth=False,
            hovertemplate="Channel %{y:.0f}<br>%{x:.1f} min · activity %{z:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    bout_times = np.asarray(bout_start_times if bout_start_times is not None else [], dtype=float)
    bout_times = bout_times[np.isfinite(bout_times)] / 60
    figure.add_trace(
        go.Bar(
            x=bout_times,
            y=np.full(len(bout_times), 0.22),
            base=0.39,
            width=0.009,
            marker={"color": "#C94A4A", "line": {"width": 0}},
            name="bout start",
            customdata=np.arange(1, len(bout_times) + 1),
            hovertemplate="Bout %{customdata}<br>%{x:.2f} min<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    figure.add_annotation(
        x=0,
        y=0.50,
        xref="paper",
        yref="y2",
        text="Bout start",
        showarrow=False,
        xanchor="right",
        xshift=-8,
        yanchor="middle",
        font={"size": 10, "color": MUTED},
    )
    figure.update_xaxes(
        showticklabels=False, showgrid=False, fixedrange=True, row=1, col=1
    )
    figure.update_xaxes(
        title={"text": "Recording time (min)", "font": {"size": 12}, "standoff": 14},
        showgrid=False, fixedrange=True, row=2, col=1
    )
    figure.update_yaxes(
        title="Channel",
        tickmode="array",
        tickvals=[0, 64, 128, 192, 256, 320, 383],
        ticktext=["0", "64", "128", "192", "256", "320", "384"],
        range=[-0.5, 383.5],
        showticklabels=True,
        showgrid=False,
        fixedrange=True,
        row=1,
        col=1,
    )
    figure.update_yaxes(
        title="Bouts",
        visible=False,
        range=[0, 1],
        fixedrange=True,
        row=2,
        col=1,
    )
    styled = style_detail_figure(figure, height=height)
    styled.update_layout(
        dragmode=False,
        hovermode="closest",
        uirevision="ephys-activity-viewer",
        margin={"l": 58, "r": 62, "t": 18, "b": 58},
        showlegend=False,
    )
    return styled


def build_peri_bout_figure(peri_bout, height=300):
    time_s = peri_bout["time_s"]
    baseline_mask = (time_s >= -4) & (time_s <= -1)

    def to_zscore(values):
        baseline = values[baseline_mask]
        center = np.nanmean(baseline)
        spread = np.nanstd(baseline)
        return (values - center) / (spread if spread > 1e-9 else 1.0), spread

    mean_z, _ = to_zscore(np.asarray(peri_bout["mean_hz"], dtype=float))
    figure = go.Figure()
    for region, region_rate in peri_bout.get("regions", {}).items():
        region_z, _ = to_zscore(region_rate)
        region_z = gaussian_filter1d(region_z, sigma=1.0)
        figure.add_trace(
            go.Scatter(
                x=time_s,
                y=region_z,
                mode="lines",
                name=region,
                line={"color": brain_region_color(region), "width": 1.8},
                opacity=0.88,
                hovertemplate=(
                    f"<b>{region}</b><br>%{{x:.1f}} s · %{{y:.2f}} Hz / good unit"
                    "<extra></extra>"
                ),
            )
        )
    figure.add_trace(
        go.Scatter(
            x=time_s,
            y=mean_z,
            mode="lines",
            line={"color": "#172033", "width": 2.8, "dash": "dash"},
            hovertemplate="%{x:.1f} s · %{y:.2f} Hz / good unit<extra></extra>",
            showlegend=True,
            name="Global",
            visible=False,
        )
    )
    figure.add_vline(x=0, line={"color": "#C94A4A", "width": 2, "dash": "dot"})
    figure.add_annotation(
        x=0,
        y=1,
        xref="x",
        yref="paper",
        text="Arrival on site",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font={"size": 11, "color": "#A84747"},
    )
    figure.update_xaxes(title="Time from arrival on site (s)", range=[-4, 8], fixedrange=True)
    figure.update_yaxes(title="Firing-rate z-score · baseline −4 to −1 s", fixedrange=True)
    styled = style_detail_figure(figure, height=height)
    styled.update_layout(
        margin={"l": 62, "r": 138, "t": 30, "b": 46},
        legend={
            "orientation": "v",
            "yanchor": "middle",
            "y": 0.5,
            "xanchor": "left",
            "x": 1.02,
            "title": None,
            "font": {"size": 11},
        },
        showlegend=True,
    )
    return styled


def build_qc_figure(units):
    grouped_labels = units["bombcell_label"].astype(str).replace(
        {"non_soma_good": "non_soma", "non_soma_mua": "non_soma"}
    )
    counts = grouped_labels.value_counts()
    good_count = int((units["bombcell_label"].astype(str) == "good").sum())
    colors = {
        "good": "#4B9B7B",
        "mua": "#C29A4A",
        "noise": "#B97070",
        "non_soma": "#8175AD",
        "unlabelled": "#9AA5B1",
    }
    figure = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.62,
            sort=False,
            marker={
                "colors": [colors.get(label, "#94A3B8") for label in counts.index],
                "line": {"color": PANEL_BG, "width": 3},
            },
            textinfo="label+percent",
            textposition="outside",
            automargin=True,
            hovertemplate="<b>%{label}</b><br>%{value} units · %{percent}<extra></extra>",
        )
    )
    for text, y, color, size in [
        (str(int(counts.sum())), .655, NAVY, 23),
        ("units", .585, NAVY, 10),
        (str(good_count), .415, "#4B9B7B", 23),
        ("good", .345, "#4B9B7B", 10),
    ]:
        figure.add_annotation(
            text=f"<b>{text}</b>" if size > 10 else text,
            x=.5, y=y, showarrow=False,
            font={"color": color, "size": size},
        )
    styled = style_detail_figure(figure, height=390)
    styled.update_layout(
        margin={"l": 70, "r": 70, "t": 34, "b": 76},
        uniformtext={"minsize": 11, "mode": "show"},
    )
    return styled


DEFAULT_BOMBCELL_MUA_THRESHOLDS = {
    "amplitude_median": {"greater": 30.0, "less": None, "abs": True},
    "snr": {"greater": 5.0, "less": None},
    "amplitude_cutoff": {"greater": None, "less": 0.20},
    "num_spikes": {"greater": 300.0, "less": None},
    "rp_contamination": {"greater": None, "less": 0.10},
    "presence_ratio": {"greater": 0.50, "less": None},
    "drift_ptp": {"greater": None, "less": 100.0},
}


BOMBCELL_CRITERION_LABELS = {
    "amplitude_median": ("Amplitude median", "µV"),
    "snr": ("SNR", ""),
    "amplitude_cutoff": ("Amplitude cutoff", ""),
    "num_spikes": ("Spike count", ""),
    "rp_contamination": ("RP contamination", ""),
    "presence_ratio": ("Presence ratio", ""),
    "drift_ptp": ("Drift PTP", "µm"),
}


def load_bombcell_mua_thresholds(config_path: str, signature=None):
    """Read the active MUA threshold update from the ephys pipeline config."""
    del signature
    path = Path(config_path)
    if not path.is_file():
        return DEFAULT_BOMBCELL_MUA_THRESHOLDS.copy(), "built-in fallback"
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "update":
                continue
            target = ast.get_source_segment(source, node.func.value) or ""
            if "BOMBCELL_THRESHOLDS" not in target or "mua" not in target.lower():
                continue
            candidate = ast.literal_eval(node.args[0])
            if isinstance(candidate, dict):
                active = {
                    str(name): bounds for name, bounds in candidate.items()
                    if isinstance(bounds, dict)
                    and (bounds.get("greater") is not None or bounds.get("less") is not None)
                }
                if active:
                    return active, str(path)
    except (OSError, SyntaxError, ValueError):
        pass
    return DEFAULT_BOMBCELL_MUA_THRESHOLDS.copy(), "built-in fallback"


def format_bombcell_threshold(bounds, unit=""):
    lower, upper = bounds.get("greater"), bounds.get("less")
    prefix = "abs " if bounds.get("abs") else ""
    suffix = f" {unit}" if unit else ""
    if lower is not None and upper is not None:
        return f"{prefix}≥ {lower:g} and ≤ {upper:g}{suffix}"
    if lower is not None:
        return f"{prefix}≥ {lower:g}{suffix}"
    return f"{prefix}≤ {upper:g}{suffix}"


def build_qc_selectivity_figure(units):
    """Show independent rejection rates using the active ephys Bombcell config."""
    config_signature = source_signature(BOMBCELL_CONFIG) if BOMBCELL_CONFIG.is_file() else None
    thresholds, _ = load_bombcell_mua_thresholds(str(BOMBCELL_CONFIG), config_signature)
    eligible_units = units[units["bombcell_label"].astype(str) != "noise"]
    rows = []
    for column, bounds in thresholds.items():
        if column not in eligible_units.columns:
            continue
        label, unit = BOMBCELL_CRITERION_LABELS.get(
            column, (column.replace("_", " ").title(), "")
        )
        values = pd.to_numeric(eligible_units[column], errors="coerce").dropna()
        if values.empty:
            continue
        tested_values = values.abs() if bounds.get("abs") else values
        passed = pd.Series(True, index=values.index)
        if bounds.get("greater") is not None:
            passed &= tested_values >= float(bounds["greater"])
        if bounds.get("less") is not None:
            passed &= tested_values <= float(bounds["less"])
        passed_count = int(passed.sum())
        rows.append({
            "criterion": label, "passed": passed_count, "tested": int(len(values)),
            "passed_pct": 100 * passed_count / len(values),
            "threshold": format_bombcell_threshold(bounds, unit),
        })
    if not rows:
        return None
    view = pd.DataFrame(rows).sort_values(
        ["passed_pct", "criterion"], ascending=[False, True]
    ).reset_index(drop=True)
    colors = ["#7289B0"] * len(view)
    figure = go.Figure(go.Bar(
        x=view["passed_pct"], y=view["criterion"], orientation="h",
        marker={"color": colors, "cornerradius": 6, "line": {"width": 0}},
        text=[f"{value:.0f}%" for value in view["passed_pct"]],
        textposition="inside", insidetextanchor="end",
        textfont={"color": "#FFFFFF", "size": 11},
        customdata=np.column_stack([view["passed"], view["tested"], view["threshold"]]),
        hovertemplate=("<b>%{y}</b><br>%{customdata[0]} / %{customdata[1]} units pass"
                       "<br>Pass threshold: %{customdata[2]}<extra></extra>"),
    ))
    figure.update_xaxes(title="Units passing independently (%)", range=[0, 105], showgrid=False)
    figure.update_yaxes(
        title=None, showgrid=False, categoryorder="array",
        categoryarray=view["criterion"].tolist(), autorange="reversed",
    )
    styled = style_detail_figure(figure, height=390)
    styled.update_layout(margin={"l": 120, "r": 42, "t": 20, "b": 54})
    return styled
