"""Neural activity of one probe around behavioral events: population (by region) and single units.

Spike times are moved to the behavior clock with the probe's sync (``shift/<probe>/alignment_affine.json``,
behavior = a * ephys + b). Events come from the behavior session the probe was synced to, one per bout:
arrival on the site, first lick, first reward and leaving the site. Bouts are split by outcome
(correct, error, missed: the app's bout definitions).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re
import threading

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter1d

from dashboard.plots.behavior import BOUT_OUTCOME_COLORS
from dashboard.plots.behavior_figures import arrivals_from_traveling_epochs, replay_numeric_array, style_detail_figure

BIN_S = 0.05
SMOOTH_BINS = 2.0
OUTCOMES = ("Correct", "Error", "Missed")
# Event -> (label, window in s around it).
EVENTS = {
    "arrival": ("Arrival on site", (-3.0, 5.0)),
    "first_lick": ("First lick", (-3.0, 3.0)),
    "first_reward": ("First reward", (-3.0, 3.0)),
    "leave": ("Leaving the site", (-5.0, 3.0)),
}
BASELINE_END_S = -0.5
MIN_REGION_UNITS = 3
SIGMA_FLOOR_HZ = 0.5
OUTSIDE = {"void", "root", "unknown", "nan", ""}
_LAYER = re.compile(r"^(?P<area>[A-Za-z][A-Za-z-]*?)(?P<layer>1|2/3|2|3|4|5|6a|6b)$")


def region_group(acronym) -> str:
    """Cortical area without its layer (``ORBl5`` -> ``ORBl``, ``MOs2/3`` -> ``MOs``); other regions unchanged."""
    text = str(acronym or "").strip()
    match = _LAYER.match(text)
    if match and match["area"] not in {"CA", "DG", "FN"} and len(match["area"]) >= 2:
        return match["area"]
    return text or "Unknown"


def bout_events(row) -> pd.DataFrame:
    """One row per bout: outcome and the behavior-clock time (s) of each event (NaN when it did not happen)."""
    first_lick = replay_numeric_array(row.get("Time First Lick"))
    count = len(first_lick)
    if not count:
        return pd.DataFrame(columns=["bout", "outcome", *EVENTS])

    def mask(column):
        values = np.asarray(row.get(column) if row.get(column) is not None else [], dtype=bool).reshape(-1)
        return np.pad(values[:count], (0, max(0, count - len(values))))

    outcome = np.full(count, "Unclassified", dtype=object)
    for name, column in (("Manual reward", "Manual Reward Bouts"), ("Missed", "Missed Bouts"), ("Error", "Error Bouts"), ("Correct", "Correct Bouts")):
        outcome[mask(column)] = name
    arrival = arrivals_from_traveling_epochs(row.get("Traveling Epochs"), count)
    leave = np.full(count, np.nan)
    epochs = row.get("Traveling Epochs")
    if epochs is not None:
        for index, epoch in enumerate(np.asarray(epochs, dtype=object).reshape(-1)[:count]):
            values = replay_numeric_array(epoch)
            if len(values) >= 2 and index:  # travel i starts when the mouse leaves bout i (bout 0 is the session start)
                leave[index] = values[0]
    rewards = row.get("Times Rewarded Licks")
    first_reward = np.full(count, np.nan)
    if rewards is not None:
        for index, item in enumerate(np.asarray(rewards, dtype=object).reshape(-1)[:count]):
            values = replay_numeric_array(item)
            values = values[np.isfinite(values)]
            if len(values):
                first_reward[index] = values.min()
    return pd.DataFrame({"bout": np.arange(count), "outcome": outcome, "arrival": arrival,
                         "first_lick": first_lick, "first_reward": first_reward, "leave": leave})


@dataclass
class ProbeSpikes:
    """Spikes of one probe in the behavior clock, grouped by unit (``times[offsets[u]:offsets[u + 1]]``)."""
    units: pd.DataFrame
    times: np.ndarray
    offsets: np.ndarray
    events: pd.DataFrame
    start_s: float
    stop_s: float
    waveforms: object = None
    clock: tuple = (1.0, 0.0)  # behavior time = a * ephys time + b
    cache: dict = field(default_factory=dict)

    def unit_times(self, unit_id: int) -> np.ndarray:
        unit_id = int(unit_id)
        if not 0 <= unit_id < len(self.offsets) - 1:
            return np.empty(0)
        return self.times[self.offsets[unit_id]:self.offsets[unit_id + 1]]


def group_spikes(times: np.ndarray, labels: np.ndarray, unit_count: int, a: float = 1.0, b: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Spike times (moved to the behavior clock) sorted by unit, then by time, and each unit's start offset."""
    labels = np.asarray(labels, dtype=np.int64)
    times = np.asarray(times, dtype=float)
    count = min(len(times), len(labels))
    labels, times = labels[:count], times[:count]
    keep = (labels >= 0) & (labels < unit_count) & np.isfinite(times)
    labels, times = labels[keep], a * times[keep] + b
    order = np.lexsort((times, labels))
    offsets = np.searchsorted(labels[order], np.arange(unit_count + 1))
    return times[order], offsets


def trial_counts(spikes: np.ndarray, events: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Spike counts of one unit per event (rows) and per bin of ``edges`` relative to the event (columns)."""
    if not len(events):
        return np.zeros((0, len(edges) - 1))
    positions = np.searchsorted(spikes, events[:, None] + edges[None, :])
    return np.diff(positions, axis=1).astype(float)


def _window(event: str, span: tuple[float, float] | None = None) -> tuple[str, np.ndarray, np.ndarray]:
    label, (left, right) = EVENTS[event]
    if span is not None:
        left, right = span
    edges = np.round(np.arange(left, right + BIN_S / 2, BIN_S), 6)
    return label, edges, (edges[:-1] + edges[1:]) / 2


def _event_rows(data: ProbeSpikes, event: str, span: tuple[float, float] | None = None) -> pd.DataFrame:
    """Bouts with this event inside the recording (the whole window must fit)."""
    _, (left, right) = EVENTS[event]
    if span is not None:
        left, right = span
    rows = data.events[np.isfinite(data.events[event].to_numpy(float))]
    times = rows[event].to_numpy(float)
    return rows[(times + left >= data.start_s) & (times + right <= data.stop_s)]


def population(data: ProbeSpikes, event: str) -> dict:
    """Z-scored peri-event responses of the good units: mean per region and outcome, and every unit by depth."""
    if event not in EVENTS:
        raise ValueError(f"Unknown event: {event}")
    key = ("population", event)
    if key in data.cache:
        return data.cache[key]
    label, edges, centers = _window(event)
    rows = _event_rows(data, event)
    good = data.units[(data.units["bombcell_label"] == "good") & data.units["depth_um"].notna()].sort_values("depth_um")
    times = rows[event].to_numpy(float)
    outcomes = rows["outcome"].to_numpy(str)
    baseline = centers < BASELINE_END_S
    z_all, z_by = [], {name: [] for name in OUTCOMES}
    for unit_id in good["unit_id"].astype(int):
        rates = trial_counts(data.unit_times(unit_id), times, edges) / BIN_S
        mean = gaussian_filter1d(rates.mean(axis=0), SMOOTH_BINS) if len(rates) else np.zeros(len(centers))
        center = mean[baseline].mean()
        sigma = max(mean[baseline].std(), SIGMA_FLOOR_HZ)
        z_all.append((mean - center) / sigma)
        for name in OUTCOMES:
            chosen = rates[outcomes == name]
            values = gaussian_filter1d(chosen.mean(axis=0), SMOOTH_BINS) if len(chosen) else np.full(len(centers), np.nan)
            z_by[name].append((values - center) / sigma)
    z_all = np.asarray(z_all).reshape(len(good), len(centers))
    z_by = {name: np.asarray(values).reshape(len(good), len(centers)) for name, values in z_by.items()}
    groups = np.asarray([str(value) for value in good["brain_region"].map(region_group)], dtype=object)
    regions = []
    for name in dict.fromkeys(groups[::-1]):  # surface first
        members = (groups == name)
        # Outside the brain, and fibre tracts (lower-case Allen acronyms: ccb, int, fa…).
        if name.casefold() in OUTSIDE or name[:1].islower() or members.sum() < MIN_REGION_UNITS:
            continue
        regions.append({"region": str(name), "units": int(members.sum()), "rows": members})
    trials = {name: int((outcomes == name).sum()) for name in OUTCOMES}
    result = {
        "event": event, "label": label, "time_s": centers, "units": good, "z_all": z_all, "z_by": z_by,
        "regions": regions, "trials": trials, "total_trials": int(len(rows)), "groups": groups,
    }
    data.cache[key] = result
    return result


def _axis_title(label: str) -> str:
    return f"Time from {label[0].lower()}{label[1:]} (s)"


def population_figures(result: dict, outcomes: tuple[str, ...] = OUTCOMES) -> dict:
    """Region × outcome response grid (``outcomes`` only) and the depth-sorted heatmap of every good unit."""
    centers, label = result["time_s"], result["label"]
    regions = result["regions"]
    grid = None
    if regions:
        columns = min(3, len(regions))
        rows = int(np.ceil(len(regions) / columns))
        grid = make_subplots(rows=rows, cols=columns, shared_xaxes=True, horizontal_spacing=0.05, vertical_spacing=0.16,
                             subplot_titles=[f"{item['region']} · {item['units']} units" for item in regions])
        for index, item in enumerate(regions):
            row, column = index // columns + 1, index % columns + 1
            for name in outcomes:
                values = result["z_by"][name][item["rows"]]
                values = values[np.isfinite(values).all(axis=1)]
                if not len(values):
                    continue
                mean = values.mean(axis=0)
                sem = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.zeros_like(mean)
                color = BOUT_OUTCOME_COLORS[name]
                grid.add_trace(go.Scatter(x=np.r_[centers, centers[::-1]], y=np.r_[mean + sem, (mean - sem)[::-1]], fill="toself",
                                          fillcolor=_rgba(color, 0.16), line={"width": 0}, hoverinfo="skip", showlegend=False), row=row, col=column)
                grid.add_trace(go.Scatter(x=centers, y=mean, mode="lines", line={"color": color, "width": 2}, name=name,
                                          legendgroup=name, showlegend=index == 0,
                                          hovertemplate=f"<b>{item['region']} · {name}</b><br>%{{x:.2f}} s · z %{{y:.2f}}<extra></extra>"),
                               row=row, col=column)
            grid.add_vline(x=0, line={"color": "#94A3B8", "width": 1, "dash": "dot"}, row=row, col=column)
        style_detail_figure(grid, height=240 * rows + 60)
        grid.update_layout(showlegend=len(outcomes) > 1, margin={"l": 50, "r": 16, "t": 52, "b": 46},
                           legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.0, "yanchor": "bottom", "yref": "container", "font": {"size": 11}})
        grid.update_annotations(font={"size": 12, "color": "#172033"})
        grid.update_xaxes(range=[centers[0], centers[-1]], fixedrange=True)
        grid.update_yaxes(fixedrange=True, zeroline=True, zerolinecolor="#CBD5E1")
        for column in range(1, columns + 1):
            grid.update_xaxes(title_text=_axis_title(label), title_font={"size": 11}, row=rows, col=column)
        grid.update_yaxes(title_text="z-score", title_font={"size": 11}, col=1)

    heat = None
    units = result["units"]
    if len(units):
        z = np.clip(result["z_all"], -4, 4)
        groups = result["groups"]
        depth = units["depth_um"].to_numpy(float)
        hover = [f"Unit {unit} · {region} · {value:.0f} µm" for unit, region, value in zip(units["unit_id"], units["brain_region"], depth)]
        heat = go.Figure(go.Heatmap(x=centers, y=np.arange(len(units)), z=z, zmid=0, zmin=-4, zmax=4, colorscale="RdBu_r",
                                    customdata=np.repeat(np.asarray(hover, dtype=object)[:, None], len(centers), axis=1),
                                    hovertemplate="%{customdata}<br>%{x:.2f} s · z %{z:.2f}<extra></extra>",
                                    colorbar={"title": {"text": "z", "side": "right"}, "thickness": 10, "len": 0.8}))
        ticks, labels = [], []
        start = 0
        for index in range(1, len(groups) + 1):
            if index == len(groups) or groups[index] != groups[start]:
                if index - start >= 2:
                    ticks.append((start + index - 1) / 2)
                    labels.append(groups[start])
                if start:
                    heat.add_hline(y=start - 0.5, line={"color": "rgba(23,32,51,.35)", "width": 1})
                start = index
        heat.add_vline(x=0, line={"color": "#172033", "width": 1, "dash": "dot"})
        style_detail_figure(heat, height=max(320, min(760, 8 * len(units) + 90)))
        heat.update_layout(margin={"l": 72, "r": 16, "t": 16, "b": 46})
        heat.update_xaxes(title_text=_axis_title(label), fixedrange=True)
        heat.update_yaxes(tickvals=ticks, ticktext=labels, title_text="Good units · tip at the bottom", fixedrange=True, showgrid=False)
    return {"regions_figure": grid, "units_figure": heat}


UNIT_RATE_BIN_S = 10.0


def unit_rates_over_time(data: ProbeSpikes, stop_s: float | None = None, bin_s: float = UNIT_RATE_BIN_S) -> dict | None:
    """Firing rate of every packed (good) unit in ``bin_s`` windows of the ephys clock, units sorted by depth.

    ``relative`` is log2(rate / the unit's mean rate), so units firing at 1 Hz and 20 Hz share one scale.
    ``normalized`` is the rate smoothed over ~1 min and stretched between the unit's own 2nd and 98th percentiles."""
    a, b = data.clock
    spikes = np.diff(data.offsets)
    units = data.units.copy()
    units["unit_id"] = units["unit_id"].astype(int)
    units = units[(units["unit_id"] >= 0) & (units["unit_id"] < len(spikes))]
    units = units[spikes[units["unit_id"].to_numpy()] > 0]
    if units.empty:
        return None
    depth = units["depth_um"].astype(float) if "depth_um" in units else pd.Series(np.nan, index=units.index)
    units = units.assign(depth=depth).sort_values(["depth", "unit_id"], na_position="first")
    end = max(float(stop_s or 0.0), (data.stop_s - b) / a)
    edges = np.arange(0.0, end + bin_s, bin_s)
    if len(edges) < 2:
        return None
    rates = np.vstack([np.histogram((data.unit_times(unit) - b) / a, edges)[0] / bin_s for unit in units["unit_id"]])
    mean = rates.mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.log2(np.where(mean > 0, rates / mean, np.nan))
    relative = np.clip(np.nan_to_num(relative, nan=np.nan, neginf=-3.0), -3.0, 3.0)
    from scipy.ndimage import gaussian_filter1d
    smooth = gaussian_filter1d(rates, sigma=max(1.0, 30.0 / bin_s), axis=1, mode="nearest")
    low, top = np.percentile(smooth, 2, axis=1, keepdims=True), np.percentile(smooth, 98, axis=1, keepdims=True)
    span = np.where(top - low > 0, top - low, 1.0)
    normalized = np.clip((smooth - low) / span, 0.0, 1.0)
    return {"times": (edges[:-1] + edges[1:]) / 2, "rates": rates, "relative": relative, "normalized": normalized, "smooth": smooth,
            "unit_ids": units["unit_id"].to_numpy(), "depths": units["depth"].to_numpy(),
            "regions": units["brain_region"].astype(str).to_numpy() if "brain_region" in units else np.full(len(units), "")}


def unit_table(data: ProbeSpikes) -> list[dict]:
    """Units that have spikes: the spikepack keeps only the good ones (good and non-somatic good), not MUA nor noise."""
    columns = ["unit_id", "bombcell_label", "brain_region", "depth_um", "num_spikes", "firing_rate", "snr", "presence_ratio",
               "rp_contamination", "amplitude_median", "drift_ptp"]
    spikes = np.diff(data.offsets)
    ids = data.units["unit_id"].astype(int).to_numpy()
    packed = (ids >= 0) & (ids < len(spikes))
    packed[packed] = spikes[ids[packed]] > 0
    frame = data.units.loc[packed, [column for column in columns if column in data.units]].copy()
    frame["region"] = frame["brain_region"].map(region_group)
    frame["num_spikes"] = spikes[ids[packed]]  # spikes in the spikepack, i.e. those the other panels use
    for column in frame.select_dtypes(include="number").columns:
        if column != "unit_id":
            frame[column] = frame[column].astype(float).round(3)
    frame["unit_id"] = frame["unit_id"].astype(int)
    return frame.replace({np.nan: None}).to_dict("records")


def autocorrelogram(spikes: np.ndarray, half_ms: float = 50.0, bin_ms: float = 1.0, limit: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Spike counts at each lag (ms, centre of the bins, the zero lag excluded) over at most ``limit`` spikes."""
    spikes = np.asarray(spikes, dtype=float)[:limit]
    edges = np.arange(-half_ms, half_ms + bin_ms / 2, bin_ms) / 1000
    if len(spikes) < 2:
        return (edges[:-1] + edges[1:]) / 2 * 1000, np.zeros(len(edges) - 1)
    positions = np.searchsorted(spikes, spikes[:, None] + edges[None, :])
    counts = np.diff(positions, axis=1).sum(axis=0).astype(float)
    zero = np.flatnonzero((edges[:-1] <= 0) & (edges[1:] > 0))
    counts[zero] -= len(spikes)  # each spike with itself
    return (edges[:-1] + edges[1:]) / 2 * 1000, counts


RAW_SPIKES = 50
WAVEFORM_BEFORE = 30  # samples before the spike in the saved templates (1 ms of 90)
WAVEFORM_SAMPLES = 90


def raw_waveforms(cbin: str, spike_s: np.ndarray, channel: int, count: int = RAW_SPIKES, seed: int = 0) -> np.ndarray:
    """``count`` spikes picked at random, read from the raw AP band on ``channel`` (µV, spikes × samples).

    Each one is high-passed at 300 Hz and re-referenced to the median of all channels, on the same
    window as the saved templates (1 ms before, 2 ms after), so it overlays the mean waveform.
    """
    import spikeglx
    from scipy.signal import butter, sosfiltfilt

    spike_s = np.asarray(spike_s, dtype=float)
    if not len(spike_s):
        return np.zeros((0, WAVEFORM_SAMPLES))
    chosen = np.sort(np.random.default_rng(seed).choice(spike_s, size=min(count, len(spike_s)), replace=False))
    reader = spikeglx.Reader(cbin)
    fs, pad = float(reader.fs), 300
    sos = butter(3, 300, btype="highpass", fs=fs, output="sos")
    traces = []
    for time in chosen:
        first = int(round(time * fs)) - WAVEFORM_BEFORE - pad
        last = first + WAVEFORM_SAMPLES + 2 * pad
        if first < 0 or last > reader.ns:
            continue
        chunk = sosfiltfilt(sos, reader[first:last, :reader.nc - reader.nsync].T * 1e6, axis=1)
        chunk -= np.median(chunk, axis=0, keepdims=True)
        traces.append(chunk[channel, pad:pad + WAVEFORM_SAMPLES])
    return np.asarray(traces).reshape(-1, WAVEFORM_SAMPLES)


def _unit_row(data: ProbeSpikes, unit_id: int) -> pd.Series:
    unit = data.units[data.units["unit_id"] == unit_id]
    if unit.empty:
        raise LookupError(f"Unknown unit: {unit_id}")
    return unit.iloc[0]


def waveform_figure(data: ProbeSpikes, unit_id: int, raw: np.ndarray | None = None) -> go.Figure | None:
    """Saved mean waveform on the peak channel, with the ``raw`` spikes in thin lines behind it."""
    unit = _unit_row(data, unit_id)
    waveform = None
    peak = unit.get("peak_channel")
    if data.waveforms is not None and pd.notna(peak) and unit_id < data.waveforms.shape[0]:
        trace = np.asarray(data.waveforms[unit_id, :, int(peak)], dtype=float)
        time_ms = (np.arange(len(trace)) - WAVEFORM_BEFORE) / 30.0
        waveform = go.Figure()
        if raw is not None and len(raw):
            # All spikes as one trace, broken by NaN, in thin light lines behind the mean.
            xs = np.concatenate([np.r_[time_ms[:raw.shape[1]], np.nan] for _ in raw])
            ys = np.concatenate([np.r_[row, np.nan] for row in raw])
            waveform.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color": "rgba(79,134,198,.28)", "width": 0.6},
                                          hoverinfo="skip", showlegend=False))
        waveform.add_trace(go.Scatter(x=time_ms, y=trace, mode="lines", line={"color": "#172033", "width": 2},
                                      hovertemplate="%{x:.2f} ms · %{y:.1f}<extra></extra>", showlegend=False))
        style_detail_figure(waveform, height=210)
        waveform.update_layout(margin={"l": 46, "r": 10, "t": 10, "b": 40})
        waveform.update_xaxes(title_text=f"ms · channel {int(peak)}", fixedrange=True)
        waveform.update_yaxes(title_text="µV", fixedrange=True)
    return waveform


def analyzer_waveform_units(folder: str) -> np.ndarray:
    """Unit of each waveform saved by the sorting analyzer (``extensions/waveforms``), in file order.

    Reads the analyzer's spike vector once (a few seconds on the NAS): keep the result.
    """
    spikes = np.load(f"{folder}/sorting/spikes.npy", mmap_mode="r")
    picked = np.load(f"{folder}/extensions/random_spikes/random_spikes_indices.npy")
    return np.asarray(spikes["unit_index"][picked])


def analyzer_waveforms(folder: str, units: np.ndarray, unit_index: int, channel: int,
                       count: int = RAW_SPIKES, seed: int = 0) -> np.ndarray | None:
    """``count`` of the spikes the sorting analyzer saved for one unit, on ``channel`` (µV, spikes × samples).

    None when the unit has no saved spike or ``channel`` is outside its saved channels.
    """
    rows = np.flatnonzero(units == unit_index)
    channels = np.flatnonzero(np.load(f"{folder}/sparsity_mask.npy", mmap_mode="r")[unit_index])
    where = np.flatnonzero(channels == channel)
    if not len(rows) or not len(where):
        return None
    rows = np.sort(np.random.default_rng(seed).choice(rows, size=min(count, len(rows)), replace=False))
    waveforms = np.load(f"{folder}/extensions/waveforms/waveforms.npy", mmap_mode="r")
    return np.asarray(waveforms[rows, :, int(where[0])], dtype=float)


UNIT_SPAN = (-5.0, 5.0)  # window of the Units raster and firing rate
VALID_COLOR = "#172033"


def unit_figures(data: ProbeSpikes, unit_id: int, event: str) -> dict:
    """Mean waveform, autocorrelogram, and raster and firing rate over the valid bouts (correct and error)."""
    if event not in EVENTS:
        raise ValueError(f"Unknown event: {event}")
    _unit_row(data, unit_id)
    spikes = data.unit_times(unit_id)
    waveform = waveform_figure(data, unit_id)

    lags, counts = autocorrelogram(spikes)
    acg = go.Figure(go.Bar(x=lags, y=counts, marker={"color": "#4F86C6", "line": {"width": 0}}, width=1.0,
                           hovertemplate="%{x:.0f} ms · %{y:.0f}<extra></extra>"))
    acg.add_vrect(x0=-1.5, x1=1.5, fillcolor="rgba(210,80,76,.12)", line_width=0)
    style_detail_figure(acg, height=210)
    acg.update_layout(margin={"l": 46, "r": 10, "t": 10, "b": 40}, bargap=0)
    acg.update_xaxes(title_text="Lag (ms)", fixedrange=True)
    acg.update_yaxes(title_text="Spikes", fixedrange=True)
    return {"waveform_figure": waveform, "acg_figure": acg, **unit_event_figures(data, unit_id, event)}


def unit_event_figures(data: ProbeSpikes, unit_id: int, event: str) -> dict:
    """Raster and firing rate of one unit over the valid bouts (correct and error), from −5 to +5 s around ``event``."""
    if event not in EVENTS:
        raise ValueError(f"Unknown event: {event}")
    spikes = data.unit_times(unit_id)
    label, edges, centers = _window(event, UNIT_SPAN)
    rows = _event_rows(data, event, UNIT_SPAN)
    rows = rows[rows["outcome"].isin(("Correct", "Error"))].sort_values("bout")
    valid = rows[event].to_numpy(float)
    left, right = edges[0], edges[-1]
    # One row per bout: ticks as tall as a row, so dense rasters stay readable.
    raster_height = int(np.clip(2.2 * len(valid) + 90, 260, 560))
    tick = float(np.clip((raster_height - 80) / max(1, len(valid)) * 1.1, 2, 7))
    raster = go.Figure()
    psth = go.Figure()
    if len(valid):
        xs, ys = [], []
        for trial, event_time in enumerate(valid):
            local = spikes[np.searchsorted(spikes, event_time + left):np.searchsorted(spikes, event_time + right)] - event_time
            xs.append(local)
            ys.append(np.full(len(local), trial))
        raster.add_trace(go.Scattergl(x=np.concatenate(xs), y=np.concatenate(ys), mode="markers",
                                      marker={"symbol": "line-ns", "size": tick, "line": {"width": 0.8, "color": VALID_COLOR}, "color": VALID_COLOR},
                                      hoverinfo="skip", showlegend=False))
        rates = trial_counts(spikes, valid, edges) / BIN_S
        mean = gaussian_filter1d(rates.mean(axis=0), SMOOTH_BINS)
        sem = gaussian_filter1d(rates.std(axis=0, ddof=1), SMOOTH_BINS) / np.sqrt(len(rates)) if len(rates) > 1 else np.zeros_like(mean)
        psth.add_trace(go.Scatter(x=np.r_[centers, centers[::-1]], y=np.r_[mean + sem, (mean - sem)[::-1]], fill="toself",
                                  fillcolor="rgba(23,32,51,.14)", line={"width": 0}, hoverinfo="skip", showlegend=False))
        psth.add_trace(go.Scatter(x=centers, y=mean, mode="lines", line={"color": VALID_COLOR, "width": 2}, showlegend=False,
                                  hovertemplate="%{x:.2f} s · %{y:.1f} Hz<extra></extra>"))
    for figure, height in ((raster, raster_height), (psth, 230)):
        figure.add_vline(x=0, line={"color": "#94A3B8", "width": 1, "dash": "dot"})
        style_detail_figure(figure, height=height)
        figure.update_layout(showlegend=False, margin={"l": 52, "r": 12, "t": 10, "b": 44})
        figure.update_xaxes(range=[left, right], title_text=_axis_title(label), fixedrange=True)
    raster.update_yaxes(title_text="Valid bouts", autorange="reversed", fixedrange=True, showgrid=False)
    psth.update_yaxes(title_text="Firing rate (Hz)", fixedrange=True, rangemode="tozero")
    return {"raster_figure": raster, "psth_figure": psth, "trials": int(len(valid)), "valid_trials": int(len(valid))}


def _rgba(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    return f"rgba({int(color[0:2], 16)},{int(color[2:4], 16)},{int(color[4:6], 16)},{alpha})"


class SpikeCache:
    """The last few probes' spikes, kept in memory (a recording's spikes take a second or two to load)."""

    def __init__(self, size: int = 3):
        self.size = size
        self.items: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.loading: dict = {}

    def get(self, key, loader):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
            pending = self.loading.setdefault(key, threading.Lock())
        with pending:
            with self.lock:
                if key in self.items:
                    return self.items[key]
            value = loader()
            with self.lock:
                self.items[key] = value
                while len(self.items) > self.size:
                    self.items.popitem(last=False)
                self.loading.pop(key, None)
            return value


RAW_WINDOW_S = 1.0
RAW_COLUMNS = 1000
RAW_CLIP_UV = 100.0


def raw_snippet_png(cbin: str, start_s: float, window_s: float = RAW_WINDOW_S, columns: int = RAW_COLUMNS) -> tuple[bytes, dict]:
    """A viewephys-like picture of the raw AP band: ``window_s`` of every channel from ``start_s`` (ephys clock),
    high-passed and destriped (IBL ``destripe``), tip at the bottom, grey from −100 to +100 µV.

    Time is pooled to ``columns`` pixels keeping the most negative sample, so spikes stay visible.
    """
    from io import BytesIO

    from PIL import Image
    import spikeglx
    from ibldsp.voltage import destripe

    reader = spikeglx.Reader(cbin)
    fs = float(reader.fs)
    duration = reader.ns / fs
    start_s = float(np.clip(start_s, 0, max(0.0, duration - window_s)))
    first = int(round(start_s * fs))
    count = int(round(window_s * fs))
    raw = reader[first:first + count, :reader.nc - reader.nsync].T
    clean = destripe(raw, fs=fs, neuropixel_version=1) * 1e6  # µV, channels × samples
    width = clean.shape[1] // columns
    pooled = clean[:, :width * columns].reshape(clean.shape[0], columns, width).min(axis=2)
    grey = np.clip((pooled + RAW_CLIP_UV) / (2 * RAW_CLIP_UV), 0, 1)
    image = Image.fromarray(np.uint8(np.round(grey[::-1] * 255)), mode="L")  # tip (channel 0) at the bottom
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue(), {"start_s": start_s, "window_s": window_s, "duration_s": duration, "channels": int(clean.shape[0])}
