"""Plotly figures and replay payloads for the Mouse data behavior views.

Pure functions with no UI framework, used by the FastAPI backend.
"""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap, to_hex
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde
from sklearn.linear_model import LinearRegression

from dashboard.plots.behavior import (
    BOUT_OUTCOME_COLORS,
    MIN_TASK_CORRECT_BOUTS,
    PROTOCOL_LABELS,
    compute_failures,
    count_valid_bouts,
    count_licks,
    count_reward_per_bout,
    count_correct_bouts,
    extract_bout_timeline_data,
    fit_exponential_trend_with_band,
    valid_bout_mask_from_row,
    prepare_session_arrays,
)

NAVY = "#263548"
PANEL_BG = "#F8FAFB"
BEHAVIOR_PLOT_COLORS = {
    "blue": "#278DBB", "violet": "#7654A8", "green": "#31956E",
    "orange": "#D18432", "rose": "#C94E6B", "gray": "#9AA8B6",
}
BEHAVIOR_PROTOCOL_COLORS = {1: "#F4D35E", 2: "#F59E0B", 3: "#CF725E", 4: "#7C3AED"}
# One linear trend per stage on the progression plots: Training 2 in yellow, Task in red.
STAGE_TREND_COLORS = {2: "#EAB308", 3: "#DC2626"}


def stage_trend_traces(x, values, protocols):
    """Linear fits of values against session index, one per stage in STAGE_TREND_COLORS."""
    x = np.asarray(x, dtype=float)
    values = np.asarray(values, dtype=float)
    protocols = np.asarray(protocols)
    traces = []
    for protocol, color in STAGE_TREND_COLORS.items():
        keep = (protocols == protocol) & np.isfinite(values) & np.isfinite(x)
        if keep.sum() < 2 or len(np.unique(x[keep])) < 2:
            continue
        slope, intercept = np.polyfit(x[keep], values[keep], 1)
        line_x = np.array([x[keep].min(), x[keep].max()])
        traces.append(go.Scatter(
            x=line_x, y=slope * line_x + intercept, mode="lines",
            name=f"{PROTOCOL_LABELS[protocol]} trend", legendgroup=f"trend-{protocol}",
            line={"color": color, "width": 2.4}, hoverinfo="skip",
        ))
    return traces


def style_detail_figure(figure, height=330):
    figure.update_layout(
        height=height,
        margin={"l": 16, "r": 16, "t": 20, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": NAVY, "size": 12},
        showlegend=False,
        hoverlabel={"bgcolor": NAVY, "font_color": "white"},
    )
    figure.update_xaxes(gridcolor="#E2E8F0", zeroline=False)
    figure.update_yaxes(gridcolor="#E2E8F0", zeroline=False)
    return figure


def replay_numeric_array(value):
    if value is None:
        return np.array([], dtype=float)
    try:
        return np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def arrivals_from_traveling_epochs(value, bout_count):
    """Return site-entry times aligned to bouts (travel i ends at the start of bout i+1)."""
    arrivals = np.full(max(0, int(bout_count)), np.nan, dtype=float)
    if value is None or len(arrivals) < 2:
        return arrivals
    ends = []
    for epoch in np.asarray(value, dtype=object).reshape(-1):
        values = replay_numeric_array(epoch)
        ends.append(values[-1] if len(values) >= 2 and np.isfinite(values[-1]) else np.nan)
    count = min(len(ends), len(arrivals) - 1)
    arrivals[1:count + 1] = np.asarray(ends[:count], dtype=float)
    return arrivals


def replay_event_times(value):
    values = []
    if value is None:
        return np.array([], dtype=float)
    for item in np.asarray(value, dtype=object).reshape(-1):
        if isinstance(item, (list, tuple, np.ndarray)):
            values.extend(replay_numeric_array(item).tolist())
        else:
            try:
                values.append(float(item))
            except (TypeError, ValueError):
                continue
    result = np.asarray(values, dtype=float)
    return np.sort(result[np.isfinite(result)])


def infer_replay_sites(samples, position_min, position_max):
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if len(samples) < 2 or np.ptp(samples) < max(8.0, 0.12 * (position_max - position_min)):
        return np.array([np.nanmedian(samples)]) if len(samples) else np.array([])
    centers = np.quantile(samples, [0.25, 0.75]).astype(float)
    for _ in range(12):
        labels = np.argmin(np.abs(samples[:, None] - centers[None, :]), axis=1)
        updated = np.array(
            [np.median(samples[labels == index]) if np.any(labels == index) else centers[index]
             for index in range(2)]
        )
        if np.allclose(updated, centers):
            break
        centers = updated
    return np.sort(centers)


def build_behavior_replay_payload(row, mouse, date):
    timestamps = replay_numeric_array(row.get("Timestamps"))
    speed = replay_numeric_array(row.get("Speed"))
    position = replay_numeric_array(row.get("Position"))
    sample_count = min(len(timestamps), len(speed), len(position))
    if sample_count < 2:
        return None

    timestamps = timestamps[:sample_count]
    speed = speed[:sample_count]
    position = position[:sample_count]
    finite = np.isfinite(timestamps) & np.isfinite(speed) & np.isfinite(position)
    timestamps, speed, position = timestamps[finite], speed[finite], position[finite]
    if len(timestamps) < 2:
        return None
    order = np.argsort(timestamps)
    timestamps, speed, position = timestamps[order], speed[order], position[order]
    time_origin = float(timestamps[0])
    time_s = timestamps - time_origin
    duration = float(time_s[-1])

    bout_for_samples = replay_numeric_array(row.get("Bout for Timestamps"))
    if len(bout_for_samples) == sample_count:
        bout_for_samples = bout_for_samples[:sample_count][finite][order]
    else:
        bout_for_samples = np.zeros(len(time_s), dtype=float)

    max_points = 45000
    stride = max(1, int(np.ceil(len(time_s) / max_points)))
    keep = np.arange(0, len(time_s), stride, dtype=int)
    if keep[-1] != len(time_s) - 1:
        keep = np.append(keep, len(time_s) - 1)

    def relative_times(value):
        values = replay_event_times(value) - time_origin
        return values[(values >= 0) & (values <= duration)]

    bout_starts_raw = replay_numeric_array(row.get("Bout Start Times"))
    arrivals_raw = arrivals_from_traveling_epochs(
        row.get("Traveling Epochs"),
        max(len(bout_starts_raw), len(replay_numeric_array(row.get("Time First Lick")))),
    )
    if not np.isfinite(arrivals_raw).any():
        arrivals_raw = replay_numeric_array(row.get("Onsite Acc Start Time"))
    first_lick_raw = replay_numeric_array(row.get("Time First Lick"))
    last_lick_raw = replay_numeric_array(row.get("Time Last Lick"))
    first_position = replay_numeric_array(row.get("Position First Lick"))
    last_position = replay_numeric_array(row.get("Position Last Lick"))
    correct = np.asarray(row.get("Correct Bouts", []), dtype=bool).reshape(-1)

    position_min = float(np.floor(np.nanmin(position) / 10) * 10)
    position_max = float(np.ceil(np.nanmax(position) / 10) * 10)
    if position_max <= position_min:
        position_max = position_min + 1
    track_period = position_max - position_min
    position_delta = np.diff(position)
    continuous_delta = (position_delta + track_period / 2) % track_period - track_period / 2
    world_position = np.r_[position[0], position[0] + np.cumsum(continuous_delta)]

    site_samples = np.concatenate(
        [first_position[np.isfinite(first_position)], last_position[np.isfinite(last_position)]]
    )
    sites = infer_replay_sites(site_samples, position_min, position_max)
    if len(sites) == 0:
        sites = np.quantile(position, [0.3, 0.7])
    site_bounds = []
    finite_site_samples = site_samples[np.isfinite(site_samples)]
    for site_index, site in enumerate(sites):
        if len(finite_site_samples):
            labels = np.argmin(np.abs(finite_site_samples[:, None] - sites[None, :]), axis=1)
            local = finite_site_samples[labels == site_index]
        else:
            local = np.array([], dtype=float)
        if len(local) >= 4:
            lower, upper = np.quantile(local, [0.08, 0.92])
            half_width = float(np.clip((upper - lower) / 2, 4.0, 15.0))
            center = float((lower + upper) / 2)
        else:
            center, half_width = float(site), 5.0
        site_bounds.append([round(center - half_width, 3), round(center + half_width, 3)])

    bout_count = max(
        len(bout_starts_raw), len(arrivals_raw), len(first_lick_raw), len(first_position), len(correct)
    )
    bout_sites = np.full(bout_count, np.nan)
    for index in range(bout_count):
        candidate = first_position[index] if index < len(first_position) else np.nan
        if not np.isfinite(candidate) and index < len(arrivals_raw) and np.isfinite(arrivals_raw[index]):
            candidate = np.interp(arrivals_raw[index], timestamps, position)
        if np.isfinite(candidate):
            bout_sites[index] = int(np.argmin(np.abs(sites - candidate)))

    # The database has no site-deactivation time yet, so the replay shows none.
    # The target site switches to the next bout's site when the mouse starts
    # travelling (start of its Traveling Epochs), a measured time.
    travel_starts = np.full(bout_count, np.nan)
    traveling = row.get("Traveling Epochs")
    if traveling is not None:
        for index, epoch in enumerate(np.asarray(traveling, dtype=object).reshape(-1)[:bout_count]):
            values = replay_numeric_array(epoch)
            if len(values) and np.isfinite(values[0]):
                travel_starts[index] = values[0]

    valid_site_indices = np.flatnonzero(np.isfinite(bout_sites))
    if len(valid_site_indices):
        active_schedule = [{"t": 0.0, "site": int(bout_sites[valid_site_indices[0]])}]
        for left, right in zip(valid_site_indices[:-1], valid_site_indices[1:]):
            leave = float(travel_starts[left] - time_origin) if np.isfinite(travel_starts[left]) else np.nan
            to_site = int(bout_sites[right])
            if 0 <= leave <= duration and to_site != active_schedule[-1]["site"]:
                active_schedule.append({"t": round(leave, 3), "site": to_site})
    else:
        active_schedule = [{"t": 0.0, "site": 0}]

    # Bout spans (start to last sample of the bout) coloured by outcome in the event timeline.
    replay_bouts = []
    timeline = extract_bout_timeline_data(row)
    if timeline is not None:
        for start, stop, outcome in zip(timeline["t_start"], timeline["t_end"], timeline["outcome"]):
            start, stop = float(start - time_origin), float(stop - time_origin)
            if stop >= 0 and start <= duration:
                replay_bouts.append({"s": round(max(start, 0.0), 3), "e": round(min(stop, duration), 3), "kind": str(outcome)})

    arrivals = []
    for index, arrival in enumerate(arrivals_raw):
        event_time = float(arrival - time_origin) if np.isfinite(arrival) else np.nan
        if not (0 <= event_time <= duration):
            continue
        site = int(bout_sites[index]) if index < len(bout_sites) and np.isfinite(bout_sites[index]) else -1
        arrivals.append(
            {
                "t": round(event_time, 3),
                "site": site,
                "correct": bool(correct[index]) if index < len(correct) else False,
                "bout": index + 1,
            }
        )

    rewarded = relative_times(row.get("Times Rewarded Licks"))
    nonrewarded = relative_times(row.get("Times Non Rewarded Licks"))
    invalid = relative_times(row.get("Times Invalid Licks"))
    bout_starts = bout_starts_raw - time_origin
    bout_starts = bout_starts[np.isfinite(bout_starts) & (bout_starts >= 0) & (bout_starts <= duration)]

    dt = np.diff(time_s)
    integrated_distance = float(np.sum(np.maximum(speed[:-1], 0) * np.maximum(dt, 0)))
    payload = {
        "mouse": str(mouse),
        "date": str(date),
        "version": str(row.get("Version", "")),
        "duration": round(duration, 3),
        "timeOrigin": round(time_origin, 6),
        "positionMin": round(position_min, 3),
        "positionMax": round(position_max, 3),
        "sitePositions": [round(float(value), 3) for value in sites],
        "siteBounds": site_bounds,
        "time": np.round(time_s[keep], 3).tolist(),
        "speed": np.round(np.maximum(speed[keep], 0), 3).tolist(),
        "position": np.round(position[keep], 3).tolist(),
        "worldPosition": np.round(world_position[keep], 3).tolist(),
        "bout": np.nan_to_num(bout_for_samples[keep], nan=0).astype(int).tolist(),
        "boutStarts": np.round(bout_starts, 3).tolist(),
        "arrivals": arrivals,
        "rewardedLicks": np.round(rewarded, 3).tolist(),
        "nonrewardedLicks": np.round(nonrewarded, 3).tolist(),
        "invalidLicks": np.round(invalid, 3).tolist(),
        "bouts": replay_bouts,
        "boutColors": BOUT_OUTCOME_COLORS,
        "activeSchedule": active_schedule,
        "summary": {
            "correctBouts": int(correct.sum()),
            "totalBouts": int(bout_count),
            "totalLicks": int(len(rewarded) + len(nonrewarded) + len(invalid)),
            "medianSpeed": round(float(np.nanmedian(speed)), 2),
            "peakSpeed": round(float(np.nanpercentile(speed, 99)), 2),
            "distanceM": round(integrated_distance / 100, 1),
        },
    }
    return payload


def build_behavior_replay_html(payload, behavior_only=False, compact=False):
    replay_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    safe_mouse = html.escape(payload["mouse"])
    safe_date = html.escape(payload["date"])
    controls = r"""
        <div class="controls">
          <button class="round-button" id="playButton" aria-label="Play">▶</button>
          <input id="scrubber" type="range" min="0" step="0.01" value="0">
          <div class="time" id="clock">00:00 / 00:00</div>
          <select id="playbackRate" aria-label="Playback speed">
            <option value="1" selected>1×</option><option value="2">2×</option><option value="5">5×</option>
            <option value="10">10×</option><option value="20">20×</option><option value="50">50×</option>
          </select>
        </div>
    """
    template = r"""
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1">
      <style>
        :root {
          --ink:#223248; --muted:#748091; --line:#D7E0E8; --panel:#E9EEF2;
          --paper:#F7FAFC; --cyan:#48B8D0; --violet:#8B75C9; --green:#54A986;
          --red:#E56D78; --orange:#E7A85C; --navy:#111B2A;
        }
        * { box-sizing:border-box; }
        html,body { margin:0; background:transparent; color:var(--ink); font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
        .replay-shell { background:transparent; border:0; padding:0; overflow:hidden; }
        .replay-head { display:flex; align-items:flex-end; justify-content:space-between; gap:20px; margin:0 2px 16px; }
        .eyebrow { color:var(--violet); font-size:11px; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
        h1 { font-size:23px; line-height:1.1; margin:5px 0 0; color:#172033; letter-spacing:-.02em; }
        h1 span { color:var(--muted); font-weight:570; margin-left:8px; }
        .summary { display:flex; gap:20px; align-items:center; justify-content:flex-end; flex-wrap:wrap; }
        .summary-item { text-align:right; min-width:68px; }
        .summary-label { color:var(--muted); font-size:10px; font-weight:750; letter-spacing:.08em; text-transform:uppercase; }
        .summary-value { color:var(--ink); font-size:15px; font-weight:750; margin-top:3px; }
        .top-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:24px; width:100%; align-items:start; }
        .top-item { min-width:0; padding:8px 4px 0; }
        .top-item > .trace-title { margin:0 0 22px; justify-content:flex-start; text-align:left; }
        .stage-card,.metrics-card { background:rgba(247,250,252,.72); border:1px solid var(--line); border-radius:15px; }
        .stage-card { position:relative; min-width:0; width:calc(100% - 116px); margin-left:72px; height:270px; overflow:hidden; background:var(--navy); border-color:#263548; }
        #scene { width:100%; height:270px; display:block; }
        .spike-probes { display:grid; gap:30px; min-width:0; width:calc(100% - 26px); margin-left:26px; height:270px; align-items:start; }
        .spike-probe { height:270px; min-width:0; position:relative; overflow:visible; background:transparent; border:0; }
        .spike-probe canvas { width:100%; height:270px; display:block; }
        .spike-probe-label { position:absolute; top:auto; bottom:0; left:0; right:0; color:#344256; text-align:center; font-size:11px; line-height:14px; font-weight:760; letter-spacing:.02em; pointer-events:none; }
        .brain-atlas { height:270px; min-width:0; position:relative; display:grid; grid-template-columns:minmax(0,1fr) 24px; column-gap:6px; align-items:center; overflow:visible; background:transparent; border:0; }
        .brain-atlas-plot { grid-column:1; width:100%; height:270px; display:block; }
        .atlas-plane-slider { grid-column:2; position:static; width:18px; height:238px; writing-mode:vertical-lr; direction:rtl; transform:none; accent-color:#7289B0; margin:0; justify-self:end; align-self:center; }
        .stage-caption { position:absolute; top:16px; left:18px; display:flex; gap:9px; align-items:center; pointer-events:none; }
        .live-dot { width:7px; height:7px; border-radius:50%; background:var(--red); box-shadow:0 0 0 5px rgba(229,109,120,.14); }
        .stage-caption span:last-child { color:#D8E2ED; font-size:11px; font-weight:750; letter-spacing:.11em; text-transform:uppercase; }
        .event-toast { position:absolute; left:50%; top:18px; transform:translate(-50%,-8px); color:white; font-size:12px; font-weight:750; padding:7px 12px; border-radius:999px; opacity:0; transition:opacity .16s ease,transform .16s ease; pointer-events:none; white-space:nowrap; }
        .event-toast.show { opacity:1; transform:translate(-50%,0); }
        .metrics-card { padding:11px; display:grid; grid-template-columns:1fr 1fr; gap:7px; align-content:start; }
        .metric { background:rgba(255,255,255,.50); border:1px solid #DCE4EA; border-radius:11px; min-height:59px; padding:8px 10px; display:flex; flex-direction:column; justify-content:center; }
        .metric.wide { grid-column:1/-1; min-height:47px; }
        .metric-label { font-size:10px; font-weight:780; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }
        .metric-value { margin-top:5px; font-size:19px; line-height:1; font-weight:790; color:var(--ink); }
        .metric-value small { font-size:11px; font-weight:650; color:var(--muted); margin-left:2px; }
        .metric-sub { margin-top:6px; color:var(--muted); font-size:10px; }
        .state-pill { align-self:flex-start; margin-top:6px; padding:5px 9px; border-radius:999px; color:white; font-size:11px; font-weight:760; background:var(--cyan); }
        .timeline-stack { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); column-gap:24px; margin-top:38px; align-items:start; }
        .timeline-column { display:grid; grid-template-columns:minmax(0,1fr); row-gap:34px; min-width:0; }
        .timeline-card { padding:8px 4px 7px; overflow:hidden; background:transparent; border:0; border-radius:0; }
        .trace-title { display:flex; align-items:center; justify-content:space-between; gap:12px; margin:0 0 22px; }
        .trace-title strong { color:#4B5563; font-size:13px; }
        .trace-title span { color:var(--muted); font-size:11px; }
        .timeline-canvas { width:100%; display:block; }
        #speedTimeline { height:125px; }
        #eventTimeline { height:135px; }
        .neural-timeline { height:145px; }
        #neuralPlots { display:grid; grid-template-columns:minmax(0,1fr); row-gap:34px; min-width:0; }
        .probe-neural { min-width:0; }
        .event-legend { display:flex; flex-wrap:wrap; align-items:center; gap:4px 12px; margin:0 0 8px 46px; color:#667384; font-size:10px; }
        .event-legend .short { display:none; }
        .compact .event-legend { gap:1px 7px; margin:0 0 4px; font-size:8.5px; line-height:11px; }
        .compact .event-legend span { gap:3px; }
        .compact .event-legend .full, .compact .event-legend .sep { display:none; }
        .compact .event-legend .short { display:inline; }
        .compact .event-legend .tick { height:9px; }
        .compact .event-legend .tick.short-tick { height:6px; margin-top:3px; }
        .compact .event-legend .swatch { width:8px; height:7px; }
        .event-legend span { display:inline-flex; align-items:center; gap:5px; white-space:nowrap; }
        .event-legend .tick { width:2px; height:11px; border-radius:1px; }
        .event-legend .tick.short-tick { height:7px; margin-top:4px; }
        .event-legend .swatch { width:11px; height:9px; border-radius:2px; }
        .event-legend .sep { width:1px; height:12px; background:#D8DEE6; }
        .legend { display:flex; align-items:center; justify-content:center; gap:8px; flex-wrap:wrap; color:#667384; font-size:9px; margin:0; }
        .legend i { width:6px; height:6px; border-radius:50%; display:inline-block; margin-right:3px; vertical-align:0; }
        .controls { margin-top:24px; padding:4px 0 0; display:grid; grid-template-columns:auto minmax(180px,1fr) auto auto; gap:14px; align-items:center; background:transparent; border:0; border-radius:0; }
        .replay-view-tabs { display:flex; gap:24px; margin:0 0 18px; }
        .replay-view-tabs button { border:0; background:transparent; padding:9px 5px; color:#748091; cursor:pointer; font-weight:650; border-bottom:2px solid transparent; }
        .replay-view-tabs button.active { color:#F04F47; border-bottom-color:#F04F47; }
        .replay-view-tabs { display:none; }
        .replay-shell:not(.behavior-only) .stage-card,
        .replay-shell:not(.behavior-only) #scene,
        .replay-shell:not(.behavior-only) .spike-probes,
        .replay-shell:not(.behavior-only) .spike-probe,
        .replay-shell:not(.behavior-only) .spike-probe canvas,
        .replay-shell:not(.behavior-only) .brain-atlas,
        .replay-shell:not(.behavior-only) .brain-atlas-plot { height:210px; }
        .replay-shell:not(.behavior-only) .atlas-plane-slider { height:185px; }
        .replay-shell:not(.behavior-only) .timeline-stack { margin-top:18px; }
        .replay-shell:not(.behavior-only) .timeline-column,
        .replay-shell:not(.behavior-only) #neuralPlots { row-gap:14px; }
        .replay-shell:not(.behavior-only) .trace-title { margin-bottom:10px; }
        .replay-shell:not(.behavior-only) .timeline-canvas { height:100px !important; }
        .replay-shell:not(.behavior-only) .controls { margin-top:12px; }
        .behavior-side-item { display:none; }
        .behavior-only .top-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:28px; }
        .behavior-only .histology-item { display:none; }
        .behavior-only .behavior-side-item { display:block; }
        .behavior-only > .timeline-stack { display:none; }
        .behavior-only .stage-card { width:100%; margin-left:0; }
        .behavior-only .behavior-side-slot .timeline-column { row-gap:24px; }
        .behavior-only .behavior-side-slot .timeline-card { padding:8px 4px 2px; }
        .behavior-only .top-item > .trace-title,
        .behavior-only .behavior-side-slot .trace-title { margin-bottom:28px; }
        .behavior-only .behavior-side-slot #eventTimeline { height:112px; }
        .behavior-only .behavior-side-slot #speedTimeline { height:112px; }
        .behavior-only .controls { margin-top:22px; }
        .behavior-only.compact .top-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:32px; }
        .behavior-only.compact .stage-card,.behavior-only.compact #scene { height:235px; }
        .behavior-only.compact .behavior-side-slot #eventTimeline,
        .behavior-only.compact .behavior-side-slot #speedTimeline { height:100px; }
        .behavior-only.compact .trace-title { margin-bottom:8px; font-size:10px; }
        .behavior-only.compact .behavior-side-slot .timeline-column { grid-template-columns:minmax(0,1fr); row-gap:12px; }
        .behavior-only.compact .controls { margin-top:12px; gap:12px; grid-template-columns:32px minmax(60px,1fr) 80px 48px; }
        .behavior-only.compact .round-button,.behavior-only.compact select { height:32px; }
        .behavior-only.compact .round-button { width:32px; }
        .behavior-only.compact .time { min-width:0; font-size:10px; }
        @media(max-width:850px) { .behavior-only.compact .top-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } .behavior-only.compact .behavior-side-slot .timeline-column { grid-template-columns:minmax(0,1fr); } }
        .replay-shell:not(.behavior-only) .top-grid { grid-template-columns:minmax(0,1.2fr) minmax(0,2fr); gap:24px; }
        .replay-shell:not(.behavior-only) .behavior-side-item { display:block; }
        .replay-shell:not(.behavior-only) .behavior-side-slot .timeline-column { grid-template-columns:repeat(2,minmax(0,1fr)); column-gap:24px; }
        @media(max-width:850px) {
          .replay-shell:not(.behavior-only) .top-grid { grid-template-columns:1fr; }
          .replay-shell:not(.behavior-only) .behavior-side-slot .timeline-column { grid-template-columns:1fr; }
        }
        .replay-shell.compact:not(.behavior-only) .top-grid {
          grid-template-columns:repeat(2,minmax(0,1fr)); gap:34px;
        }
        .replay-shell.compact:not(.behavior-only) .video-item { order:0; }
        .replay-shell.compact:not(.behavior-only) .video-item,
        .replay-shell.compact:not(.behavior-only) .histology-item {
          display:grid; grid-template-rows:26px 200px 48px auto; align-content:start;
        }
        .replay-shell.compact:not(.behavior-only) .top-item > .trace-title { grid-row:1; }
        .replay-shell.compact:not(.behavior-only) .stage-card,
        .replay-shell.compact:not(.behavior-only) .spike-probes { grid-row:2; }
        .replay-shell.compact:not(.behavior-only) .video-item > .controls { grid-row:3; }
        .replay-shell.compact:not(.behavior-only) .video-item > .behavior-side-slot,
        .replay-shell.compact:not(.behavior-only) .histology-item > #neuralPlots { grid-row:4; }

        .replay-shell.compact:not(.behavior-only) .behavior-side-item { display:none; }
        .replay-shell.compact:not(.behavior-only) .histology-item { order:2; }
        .replay-shell.compact:not(.behavior-only) .stage-card { width:100%; margin-left:0; }
        .replay-shell.compact:not(.behavior-only) .stage-card,
        .replay-shell.compact:not(.behavior-only) #scene,
        .replay-shell.compact:not(.behavior-only) .spike-probes,
        .replay-shell.compact:not(.behavior-only) .spike-probe,
        .replay-shell.compact:not(.behavior-only) .spike-probe canvas,
        .replay-shell.compact:not(.behavior-only) .brain-atlas,
        .replay-shell.compact:not(.behavior-only) .brain-atlas-plot { height:200px; }
        .replay-shell.compact:not(.behavior-only) .spike-probes { width:100%; margin-left:0; gap:4px; justify-content:center; }
        .replay-shell.compact:not(.behavior-only) .atlas-plane-slider { height:180px; }
        .replay-shell.compact:not(.behavior-only) .behavior-side-slot .timeline-column { grid-template-columns:repeat(2,minmax(0,1fr)); gap:26px; }
        .replay-shell.compact:not(.behavior-only) .video-item > .behavior-side-slot { margin-top:36px; }
        .replay-shell.compact:not(.behavior-only) .timeline-stack { grid-template-columns:1fr; margin-top:32px; }
        .replay-shell.compact:not(.behavior-only) #neuralPlots { grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:26px; margin-top:36px; }
        .replay-shell.compact:not(.behavior-only) > .timeline-stack { display:none; }
        .replay-shell.compact:not(.behavior-only) .brain-atlas { width:min(100%,278px); justify-self:start; }
        .replay-shell.compact:not(.behavior-only) .trace-title { height:18px; line-height:18px; margin-bottom:8px; }
        .replay-shell.compact:not(.behavior-only) .controls { margin-top:12px; gap:12px; grid-template-columns:32px minmax(60px,1fr) 80px 48px; }
        .replay-shell.compact:not(.behavior-only) .round-button,
        .replay-shell.compact:not(.behavior-only) select { height:32px; }
        .replay-shell.compact:not(.behavior-only) .round-button { width:32px; }
        .replay-shell.compact:not(.behavior-only) .time { min-width:0; font-size:10px; }
        @media(max-width:850px) {
          .replay-shell.compact:not(.behavior-only) .top-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
          .replay-shell.compact:not(.behavior-only) .histology-item { grid-column:auto; }
        }
        .replay-shell.compact:not(.behavior-only) .top-item { padding-top:2px; }
        .replay-shell.compact:not(.behavior-only) .timeline-canvas { height:115px !important; }
        .replay-shell.compact:not(.behavior-only) .neural-timeline { height:115px !important; }
        .replay-shell.compact:not(.behavior-only) .timeline-card { padding:5px 4px; }
        button,select { font:inherit; }
        .round-button { width:38px; height:38px; border:0; border-radius:11px; color:white; background:var(--ink); cursor:pointer; font-size:15px; transition:transform .12s ease,background .12s ease; }
        .round-button:hover { transform:translateY(-1px); background:#314762; }
        .time { min-width:94px; text-align:right; color:var(--ink); font-size:12px; font-variant-numeric:tabular-nums; font-weight:680; }
        select { height:38px; border:1px solid var(--line); color:var(--ink); background:rgba(255,255,255,.64); border-radius:10px; padding:0 10px; font-weight:700; outline:none; }
        input[type=range] { width:100%; accent-color:var(--violet); cursor:pointer; }
        @media (max-width:850px) {
          .top-grid { grid-template-columns:1fr; }
          .stage-card,.spike-probes { width:100%; margin-left:0; }
          .timeline-stack,#neuralPlots { grid-template-columns:1fr; }
          .metrics-card { grid-template-columns:repeat(3,1fr); }
          .metric.wide { grid-column:auto; }
          .replay-head { align-items:flex-start; flex-direction:column; }
          .summary { justify-content:flex-start; }
        }
      </style>
    </head>
    <body>
      <div class="replay-shell __MODE_CLASS__">
        <div class="replay-view-tabs">
          <button class="active" data-view="reconstruction">Reconstruction</button>
          <button data-view="signals">Signals</button>
        </div>
        <div class="top-grid">
          <div class="top-item video-item">
            <div class="trace-title"><strong>Behavior reconstruction</strong></div>
            <div class="stage-card">
              <canvas id="scene"></canvas>
              <div class="event-toast" id="eventToast"></div>
            </div>
            __VIDEO_CONTROLS__
          </div>
          <div class="top-item histology-item">
            <div class="trace-title"><strong>Histological view</strong></div>
            <div class="spike-probes" id="spikeProbes"></div>
          </div>
          <div class="top-item behavior-side-item">
            <div class="behavior-side-slot" id="behaviorSideSlot"></div>
          </div>
        </div>

        <div class="timeline-stack">
          <div class="timeline-column">
            <div class="timeline-card">
              <div class="trace-title"><strong>Behavioral events</strong></div>
              <div class="event-legend" id="eventLegend"></div>
              <canvas class="timeline-canvas" id="eventTimeline"></canvas>
            </div>
            <div class="timeline-card">
              <div class="trace-title"><strong>Speed</strong></div>
              <canvas class="timeline-canvas" id="speedTimeline"></canvas>
            </div>
          </div>
          <div id="neuralPlots"></div>
        </div>

        __GLOBAL_CONTROLS__
      </div>

      <script>
        const D = __DATA__;
        const replayShell = document.querySelector('.replay-shell');
        // Grow the ephys iframe with its content rather than creating an inner scrollbar.
        if (!replayShell.classList.contains('behavior-only')) {
          const resizeReplayFrame = () => {
            if (window.frameElement) {
              window.frameElement.style.height = `${Math.ceil(replayShell.getBoundingClientRect().height) + 12}px`;
            }
          };
          new ResizeObserver(resizeReplayFrame).observe(replayShell);
        }
        document.querySelectorAll('.replay-view-tabs button').forEach(button => {
          button.addEventListener('click', () => {
            replayShell.classList.toggle('signals-view', button.dataset.view === 'signals');
            document.querySelectorAll('.replay-view-tabs button').forEach(item => item.classList.toggle('active', item === button));
            window.dispatchEvent(new Event('resize'));
          });
        });
        const behaviorSideSlot = document.getElementById('behaviorSideSlot');
        if (behaviorSideSlot) {
          const behaviorColumn = document.querySelector('.timeline-stack .timeline-column');
          if (behaviorColumn) behaviorSideSlot.appendChild(behaviorColumn);
        }
        if (!replayShell.classList.contains('behavior-only') && !replayShell.classList.contains('compact')) {
          document.querySelector('.timeline-stack').prepend(document.querySelector('.histology-item'));
        }
        if(replayShell.classList.contains('compact')&&!replayShell.classList.contains('behavior-only')) {
          document.querySelector('.video-item').appendChild(behaviorSideSlot);
        }
        const scene = document.getElementById('scene');
        const speedTimeline = document.getElementById('speedTimeline');
        const eventTimeline = document.getElementById('eventTimeline');
        const neuralPlots = document.getElementById('neuralPlots');
        if(replayShell.classList.contains('compact')&&!replayShell.classList.contains('behavior-only')) {
          document.querySelector('.histology-item').appendChild(neuralPlots);
        }
        const spikeProbes = document.getElementById('spikeProbes');
        const scrubber = document.getElementById('scrubber');
        const playButton = document.getElementById('playButton');
        const playbackRate = document.getElementById('playbackRate');
        const toast = document.getElementById('eventToast');
        let currentTime = 0, previousTime = 0, playing = false, frameStamp = null;
        let toastUntil = 0, lickUntil = 0, lickColor = '#E56D78', direction = 1;
        const TIMELINE_LEFT=46, TIMELINE_RIGHT=14;
        scrubber.max = D.duration;

        const COLORS = { arrival:'#48B8D0', rewarded:'#54A986', nonrewarded:'#E7A85C', invalid:'#E56D78' };
        const byId = id => document.getElementById(id);
        (function buildEventLegend(){
          const box=byId('eventLegend'); if(!box) return;
          const add=(cls,color,label,short,alpha)=>{const item=document.createElement('span'),mark=document.createElement('i');mark.className=cls;mark.style.background=color;if(alpha)mark.style.opacity=alpha;item.appendChild(mark);for(const [text,kind] of [[label,'full'],[short,'short']]){const node=document.createElement('b');node.className=kind;node.style.fontWeight='inherit';node.textContent=text;item.appendChild(node);}box.appendChild(item);};
          add('tick',COLORS.arrival,'Arrival','Arrival');add('tick short-tick',COLORS.rewarded,'Rewarded lick','Reward');add('tick short-tick',COLORS.nonrewarded,'Non-rewarded','No reward');add('tick short-tick',COLORS.invalid,'Invalid lick','Invalid');
          const kinds=['Correct','Error','Missed','Manual reward'].filter(kind=>(D.bouts||[]).some(bout=>bout.kind===kind));
          if(kinds.length){const sep=document.createElement('span');sep.className='sep';box.appendChild(sep);kinds.forEach(kind=>add('swatch',(D.boutColors||{})[kind]||'#AEB8C4',kind+' bout',kind==='Manual reward'?'Manual':kind,'.35'));}
        })();
        const REGION_COLORS=['#8B75C9','#48B8D0','#D17A5C','#54A986','#C08A45','#C45E86'];
        const neuralViews=[], spikeViews=[];
        const probeActivities=D.probeActivities||[];
        if(replayShell.classList.contains('compact')&&!replayShell.classList.contains('behavior-only')) {
          spikeProbes.style.gridTemplateColumns=`${probeActivities.map(()=>"44px").join(" ")} minmax(0,278px)`;
        } else {
          spikeProbes.style.gridTemplateColumns=`${probeActivities.map(()=>"44px").join(" ")} minmax(0,1fr)`;
        }
        probeActivities.forEach((activity,probeIndex)=>{
          const view=document.createElement('div');view.className='timeline-card probe-neural';
          const head=document.createElement('div');head.className='trace-title';
          const title=document.createElement('strong');title.textContent=activity.probe+' activity';
          head.appendChild(title);view.appendChild(head);
          const canvas=document.createElement('canvas');canvas.className='timeline-canvas neural-timeline';view.appendChild(canvas);
          const legend=document.createElement('div');legend.className='legend';
          Object.keys(activity.regions).forEach((region,index)=>{
            const item=document.createElement('span'),dot=document.createElement('i');dot.style.background=(activity.regionColors||{})[region]||REGION_COLORS[index%REGION_COLORS.length];
            item.appendChild(dot);item.appendChild(document.createTextNode(region));legend.appendChild(item);
          });
          view.appendChild(legend);neuralPlots.appendChild(view);neuralViews.push({canvas,activity});
          const spikeCard=document.createElement('div');spikeCard.className='spike-probe';
          const spikeCanvas=document.createElement('canvas');spikeCard.appendChild(spikeCanvas);
          const spikeLabel=document.createElement('div');spikeLabel.className='spike-probe-label';spikeLabel.textContent=activity.probe;spikeCard.appendChild(spikeLabel);
          spikeProbes.appendChild(spikeCard);spikeViews.push({canvas:spikeCanvas,activity,probeIndex});
        });
        const atlasCard=document.createElement('div');atlasCard.className='brain-atlas';
        const atlasCanvas=document.createElement('canvas');atlasCanvas.className='brain-atlas-plot';atlasCard.appendChild(atlasCanvas);
        const atlasSlider=document.createElement('input');atlasSlider.type='range';atlasSlider.className='atlas-plane-slider';atlasSlider.min=0;atlasSlider.max=Math.max(0,((D.atlasSlices||{}).slices||[]).length-1);atlasSlider.step=1;atlasSlider.value=Math.max(0,Math.min(Number(atlasSlider.max),Number((D.atlasSlices||{}).defaultSlice)||0));atlasCard.appendChild(atlasSlider);
        spikeProbes.appendChild(atlasCard);

        function canvasContext(canvas, height) {
          if(!replayShell.classList.contains('behavior-only')) height=height===270?(replayShell.classList.contains('compact')?200:210):(replayShell.classList.contains('compact')?115:100);
          else if(replayShell.classList.contains('compact')) height=height===270?235:100;
          if(replayShell.classList.contains('compact')&&!replayShell.classList.contains('behavior-only')&&canvas.classList.contains('neural-timeline')) height=115;
          const width = Math.max(10, canvas.getBoundingClientRect().width);
          const ratio = window.devicePixelRatio || 1;
          const wantedW = Math.round(width * ratio), wantedH = Math.round(height * ratio);
          if (canvas.width !== wantedW || canvas.height !== wantedH) { canvas.width = wantedW; canvas.height = wantedH; }
          const ctx = canvas.getContext('2d');
          ctx.setTransform(wantedW / width,0,0,wantedH / height,0,0);
          return {ctx,width,height};
        }
        function rounded(ctx,x,y,w,h,r) {
          const radius = Math.min(r,w/2,h/2);
          ctx.beginPath(); ctx.roundRect(x,y,w,h,radius); return ctx;
        }
        function lowerBound(values, target) {
          let lo=0, hi=values.length;
          while (lo<hi) { const mid=(lo+hi)>>1; if (values[mid]<target) lo=mid+1; else hi=mid; }
          return lo;
        }
        function wrappedPosition(value) {
          const period=D.positionMax-D.positionMin;
          return ((value-D.positionMin)%period+period)%period+D.positionMin;
        }
        function sampleAt(t) {
          let right = Math.min(Math.max(lowerBound(D.time,t),1),D.time.length-1), left=right-1;
          const span = Math.max(D.time[right]-D.time[left],1e-6), alpha=(t-D.time[left])/span;
          const lerp = key => D[key][left] + (D[key][right]-D[key][left])*alpha;
          const worldPosition=lerp('worldPosition'), delta=D.worldPosition[right]-D.worldPosition[left];
          if (Math.abs(delta)>.02) direction = Math.sign(delta);
          return {speed:lerp('speed'), position:wrappedPosition(worldPosition), worldPosition, bout:alpha<.5?D.bout[left]:D.bout[right], index:right};
        }
        function activeSiteAt(t) {
          let site = D.activeSchedule.length ? D.activeSchedule[0].site : 0;
          for (const item of D.activeSchedule) { if (item.t<=t) site=item.site; else break; }
          return Math.max(0,Math.min(site,D.sitePositions.length-1));
        }
        function formatTime(seconds) {
          seconds=Math.max(0,Math.round(seconds)); const m=Math.floor(seconds/60), s=seconds%60;
          return String(m).padStart(2,'0')+':'+String(s).padStart(2,'0');
        }
        function rollingSpeed(t, seconds=2) {
          let end=Math.min(lowerBound(D.time,t),D.time.length-1), start=Math.max(0,lowerBound(D.time,t-seconds));
          let total=0,count=0; for(let i=start;i<=end;i++){total+=D.speed[i];count++;}
          return count?total/count:0;
        }
        function latestCrossed(array, from, to, objectTimes=false) {
          let found=null;
          for (const item of array) { const value=objectTimes?item.t:item; if(value>from && value<=to) found=item; if(value>to) break; }
          return found;
        }
        function flashEvents(from,to) {
          if (to<from) return;
          const candidates=[];
          const ar=latestCrossed(D.arrivals,from,to,true); if(ar)candidates.push({t:ar.t,label:'Arrival (site entry) '+(ar.site>=0?String.fromCharCode(65+ar.site):''),type:'arrival'});
          const rw=latestCrossed(D.rewardedLicks,from,to); if(rw!==null)candidates.push({t:rw,label:'Rewarded lick',type:'rewarded'});
          const nr=latestCrossed(D.nonrewardedLicks,from,to); if(nr!==null)candidates.push({t:nr,label:'Non-rewarded lick',type:'nonrewarded'});
          const iv=latestCrossed(D.invalidLicks,from,to); if(iv!==null)candidates.push({t:iv,label:'Invalid lick',type:'invalid'});
          if (!candidates.length) return;
          const event=candidates.sort((a,b)=>a.t-b.t).at(-1);
          toast.textContent=event.label; toast.style.background=COLORS[event.type]; toast.classList.add('show');
          toastUntil=performance.now()+650;
          if (['rewarded','nonrewarded','invalid'].includes(event.type)) {
            lickUntil=performance.now()+90; lickColor=COLORS[event.type];
          }
        }
        function eventNear(array,t,window=.22,objectTimes=false) {
          const values=objectTimes?array.map(item=>item.t):array;if(!values.length)return false;
          const right=lowerBound(values,t),left=Math.max(0,right-1);
          const leftDistance=Math.abs(t-values[left]),rightDistance=right<values.length?Math.abs(t-values[right]):Infinity;
          return Math.min(leftDistance,rightDistance)<=window;
        }
        function drawMouseLegacy(ctx,x,y,speed,t,licking) {
          const moving=speed>1, phase=t*Math.max(speed,4)*.22, bob=moving?Math.abs(Math.sin(phase))*3:0;
          const stretch=Math.min(speed/55,.18), scale=1.24;
          ctx.save();ctx.translate(x,y-bob);ctx.scale(direction*scale,scale);
          if(speed>5){ctx.strokeStyle='rgba(112,199,216,.12)';ctx.lineWidth=2;for(let i=0;i<3;i++){ctx.beginPath();ctx.moveTo(-42-i*9,1+i*7);ctx.lineTo(-65-i*13,1+i*7);ctx.stroke();}}
          ctx.strokeStyle='#AFC0CF';ctx.lineWidth=3;ctx.lineCap='round';ctx.beginPath();ctx.moveTo(-21,5);ctx.bezierCurveTo(-38,-2,-43,17,-58,11+Math.sin(phase)*4);ctx.stroke();
          const legA=Math.sin(phase)*9,legB=Math.sin(phase+Math.PI)*9;
          ctx.strokeStyle='#C7D4DE';ctx.lineWidth=3.4;ctx.beginPath();ctx.moveTo(-10,9);ctx.lineTo(-11+legA,20);ctx.lineTo(-4+legA,22);ctx.moveTo(-3,10);ctx.lineTo(-4+legB,20);ctx.lineTo(3+legB,22);ctx.moveTo(9,9);ctx.lineTo(8+legB,19);ctx.lineTo(15+legB,21);ctx.moveTo(15,7);ctx.lineTo(15+legA,17);ctx.lineTo(21+legA,19);ctx.stroke();
          ctx.shadowColor='rgba(72,184,208,.38)';ctx.shadowBlur=20;ctx.fillStyle='#DDE7EE';ctx.beginPath();ctx.ellipse(-1,0,26+stretch*12,14-stretch*2,-.04,0,Math.PI*2);ctx.fill();
          ctx.shadowBlur=8;ctx.fillStyle='#F4F7F9';ctx.beginPath();ctx.ellipse(22,-4,14,10,-.08,0,Math.PI*2);ctx.fill();
          ctx.fillStyle='#D7A2AF';ctx.beginPath();ctx.arc(17,-13,6,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#F2CDD4';ctx.lineWidth=1.3;ctx.stroke();
          ctx.fillStyle='#192638';ctx.beginPath();ctx.arc(27,-7,2.1,0,Math.PI*2);ctx.fill();ctx.fillStyle='#D88698';ctx.beginPath();ctx.arc(35,-2,2.5,0,Math.PI*2);ctx.fill();
          ctx.strokeStyle='#CFDAE3';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(30,-1);ctx.lineTo(43,-6);ctx.moveTo(31,1);ctx.lineTo(45,1);ctx.stroke();
          if(licking){const tongue=7+4*Math.abs(Math.sin(performance.now()/75));ctx.strokeStyle=lickColor;ctx.lineWidth=3.2;ctx.beginPath();ctx.moveTo(34,1);ctx.quadraticCurveTo(39+tongue/2,4,40+tongue,1);ctx.stroke();ctx.fillStyle=lickColor;ctx.beginPath();ctx.arc(40+tongue,1,2.1,0,Math.PI*2);ctx.fill();}
          ctx.restore();
        }
        function drawMouse(ctx,x,y,speed,t,licking,lickIndicatorColor) {
          const moving=speed>1, cadence=2.0+Math.min(speed,55)*.075;
          const phase=t*cadence*Math.PI*2, stride=moving?Math.min(11,3+speed*.18):1.2;
          const bob=moving?(1-Math.cos(phase*2))*0.8:0, stretch=Math.min(speed/70,.14), scale=1.24;
          ctx.save();ctx.translate(x,y-bob);ctx.scale(direction*scale,scale);ctx.lineCap='round';ctx.lineJoin='round';
          if(speed>7){ctx.strokeStyle='rgba(112,199,216,.11)';ctx.lineWidth=2;for(let i=0;i<3;i++){ctx.beginPath();ctx.moveTo(-42-i*9,2+i*7);ctx.lineTo(-63-i*12,2+i*7);ctx.stroke();}}
          ctx.strokeStyle='#AFC0CF';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(-21,5);ctx.bezierCurveTo(-38,-3,-44,15,-59,10+Math.sin(phase*.5)*3);ctx.stroke();
          function leg(anchorX,offset,far){
            const p=phase+offset,swing=Math.sin(p)*stride,lift=moving?Math.max(0,-Math.cos(p))*5:0;
            ctx.strokeStyle=far?'rgba(174,191,204,.68)':'#C7D4DE';ctx.lineWidth=far?2.7:3.3;
            ctx.beginPath();ctx.moveTo(anchorX,7);ctx.quadraticCurveTo(anchorX+swing*.30,14-lift*.30,anchorX+swing*.72,18-lift*.65);ctx.lineTo(anchorX+swing,22-lift);ctx.lineTo(anchorX+swing+5,22-lift);ctx.stroke();
          }
          leg(-11,Math.PI,true);leg(10,0,true);leg(-5,0,false);leg(16,Math.PI,false);
          ctx.shadowColor='rgba(72,184,208,.38)';ctx.shadowBlur=20;ctx.fillStyle='#DDE7EE';ctx.beginPath();ctx.ellipse(-1,0,26+stretch*12,14-stretch*2,-.04,0,Math.PI*2);ctx.fill();
          ctx.shadowBlur=8;ctx.fillStyle='#F4F7F9';ctx.beginPath();ctx.ellipse(22,-4,14,10,-.08,0,Math.PI*2);ctx.fill();
          ctx.fillStyle='#D7A2AF';ctx.beginPath();ctx.arc(17,-13,6,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#F2CDD4';ctx.lineWidth=1.3;ctx.stroke();
          ctx.fillStyle='#192638';ctx.beginPath();ctx.arc(27,-7,2.1,0,Math.PI*2);ctx.fill();ctx.fillStyle='#D88698';ctx.beginPath();ctx.arc(35,-2,2.5,0,Math.PI*2);ctx.fill();
          ctx.strokeStyle='#CFDAE3';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(30,-1);ctx.lineTo(43,-6);ctx.moveTo(31,1);ctx.lineTo(45,1);ctx.stroke();
          ctx.restore();
        }
        function drawScene(t,sample) {
          const {ctx,width:w,height:h}=canvasContext(scene,270);
          const bg=ctx.createLinearGradient(0,0,w,h);bg.addColorStop(0,'#0C1624');bg.addColorStop(1,'#172538');ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
          const margin=28,trackY=h*.50,trackH=104,trackW=w-2*margin,mouseX=w*.47,worldScale=Math.min(7.2,w/125),headX=mouseX+direction*35;
          ctx.fillStyle='rgba(255,255,255,.025)';rounded(ctx,margin-8,trackY-trackH/2-13,trackW+16,trackH+26,22).fill();ctx.fillStyle='#26384B';rounded(ctx,margin,trackY-trackH/2,trackW,trackH,14).fill();
          ctx.save();rounded(ctx,margin,trackY-trackH/2,trackW,trackH,14);ctx.clip();
          const period=D.positionMax-D.positionMin,worldX=p=>headX+(p-sample.worldPosition)*worldScale;
          ctx.strokeStyle='rgba(216,226,237,.13)';ctx.lineWidth=2;const markStart=Math.floor((sample.worldPosition-trackW/worldScale/2)/10)*10,markStop=sample.worldPosition+trackW/worldScale/2;for(let mark=markStart;mark<=markStop;mark+=10){const x=worldX(mark);if(x<margin||x>margin+trackW)continue;ctx.beginPath();ctx.moveTo(x,trackY+30);ctx.lineTo(x+direction*8,trackY+30);ctx.stroke();ctx.fillStyle='#718296';ctx.font='600 9px Inter, sans-serif';ctx.textAlign='center';ctx.fillText(Math.round(wrappedPosition(mark)),x,trackY+48);}
          ctx.strokeStyle='rgba(216,226,237,.14)';ctx.setLineDash([15,17]);ctx.beginPath();ctx.moveTo(margin+12,trackY);ctx.lineTo(margin+trackW-12,trackY);ctx.stroke();ctx.setLineDash([]);
          const active=activeSiteAt(t);
          let lickNow=performance.now()<lickUntil,currentLickColor=lickColor;
          if(eventNear(D.rewardedLicks,t,.045)){lickNow=true;currentLickColor=COLORS.rewarded;}
          else if(eventNear(D.nonrewardedLicks,t,.045)){lickNow=true;currentLickColor=COLORS.nonrewarded;}
          else if(eventNear(D.invalidLicks,t,.045)){lickNow=true;currentLickColor=COLORS.invalid;}
          let lickSite=0,lickDistance=Infinity;D.sitePositions.forEach((site,index)=>{const raw=Math.abs(sample.position-site),distance=Math.min(raw,period-raw);if(distance<lickDistance){lickDistance=distance;lickSite=index;}});
          const siteColors={solid:'#4A9FC7',active:'rgba(74,159,199,.34)',inactive:'rgba(74,159,199,.075)'};
          D.sitePositions.forEach((site,index)=>{const bounds=(D.siteBounds&&D.siteBounds[index])||[site-5,site+5],nearestLap=Math.round((sample.worldPosition-site)/period),colors=siteColors;for(let lap=nearestLap-1;lap<=nearestLap+1;lap++){const x1=worldX(bounds[0]+lap*period),x2=worldX(bounds[1]+lap*period),left=Math.min(x1,x2),right=Math.max(x1,x2),isActive=index===active,isLickPulse=lickNow&&index===lickSite;if(right<margin||left>margin+trackW)continue;const roadTop=trackY-trackH/2,roadBottom=trackY+trackH/2;ctx.fillStyle=isActive?colors.active:colors.inactive;ctx.fillRect(left,roadTop,right-left,roadBottom-roadTop);if(isLickPulse){ctx.save();ctx.globalAlpha=.38;ctx.shadowColor=currentLickColor;ctx.shadowBlur=10;ctx.fillStyle=currentLickColor;ctx.fillRect(left,roadTop,right-left,roadBottom-roadTop);ctx.restore();}ctx.strokeStyle=isLickPulse?currentLickColor:(isActive?colors.solid:'rgba(74,159,199,.20)');ctx.lineWidth=isLickPulse?3:(isActive?2.5:1);ctx.beginPath();ctx.moveTo(left,roadTop);ctx.lineTo(left,roadBottom);ctx.moveTo(right,roadTop);ctx.lineTo(right,roadBottom);ctx.stroke();ctx.fillStyle=isActive?colors.solid:'rgba(74,159,199,.42)';ctx.font='750 10px Inter, sans-serif';ctx.textAlign='center';ctx.fillText('SITE '+String.fromCharCode(65+index),(left+right)/2,roadTop-13);}});
          drawMouse(ctx,mouseX,trackY-5,sample.speed,t,false,currentLickColor);
          ctx.restore();
          const progress=Math.max(0,Math.min(1,t/D.duration));ctx.fillStyle='rgba(255,255,255,.09)';rounded(ctx,margin,h-36,trackW,4,2).fill();ctx.fillStyle='#8B75C9';rounded(ctx,margin,h-36,trackW*progress,4,2).fill();
        }
        function timelineWindow(t){const size=Math.min(6,Math.max(D.duration,1e-6)),start=t-size*.375;return {start,end:start+size};}
        function drawCursor(ctx,t,start,end,left,width,top,height){const x=left+(t-start)/(end-start)*width;ctx.strokeStyle='#111111';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x,top-2);ctx.lineTo(x,top+height+2);ctx.stroke();}
        function drawTimeLabels(ctx,start,end,left,width,height){ctx.textAlign='center';ctx.fillStyle='#596A7C';ctx.font='11px Arial, sans-serif';for(let k=0;k<=3;k++){const value=start+(end-start)*k/3;if(value<0||value>D.duration)continue;const x=left+width*k/3;ctx.fillText(formatTime(value),x,height-7);}}
        function smoothedSpeed(index){let weighted=0,total=0;for(let offset=-2;offset<=2;offset++){const i=Math.max(0,Math.min(D.speed.length-1,index+offset)),weight=3-Math.abs(offset);weighted+=D.speed[i]*weight;total+=weight;}return weighted/total;}
        function drawSpeedTimeline(t){const {ctx,width:w,height:h}=canvasContext(speedTimeline,125),left=TIMELINE_LEFT,right=TIMELINE_RIGHT,top=8,bottom=22,plotW=w-left-right,plotH=h-top-bottom,{start,end}=timelineWindow(t),peak=Math.max(10,D.summary.peakSpeed*1.08);ctx.clearRect(0,0,w,h);ctx.strokeStyle='rgba(116,128,145,.15)';ctx.lineWidth=1;ctx.font='10px Inter, sans-serif';ctx.fillStyle='#8290A0';ctx.textAlign='right';for(let k=0;k<=2;k++){const y=top+plotH*k/2;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(left+plotW,y);ctx.stroke();ctx.fillText((peak*(1-k/2)).toFixed(0),left-8,y+3);}const i0=Math.max(0,lowerBound(D.time,start)-1),i1=Math.min(D.time.length-1,lowerBound(D.time,end)+1),points=[];for(let i=i0;i<=i1;i++){const x=left+(D.time[i]-start)/(end-start)*plotW,y=top+plotH-smoothedSpeed(i)/peak*plotH;points.push([x,Math.max(top,Math.min(top+plotH,y))]);}if(points.length){const fill=ctx.createLinearGradient(0,top,0,top+plotH);fill.addColorStop(0,'rgba(72,184,208,.30)');fill.addColorStop(1,'rgba(72,184,208,.02)');ctx.beginPath();ctx.moveTo(points[0][0],top+plotH);for(const p of points)ctx.lineTo(p[0],p[1]);ctx.lineTo(points.at(-1)[0],top+plotH);ctx.closePath();ctx.fillStyle=fill;ctx.fill();ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.strokeStyle=COLORS.arrival;ctx.lineWidth=2.2;ctx.stroke();}drawCursor(ctx,t,start,end,left,plotW,top,plotH);drawTimeLabels(ctx,start,end,left,plotW,h);}
        function visibleEvents(events,start,end,objectTimes=false){return events.filter(item=>{const value=objectTimes?item.t:item;return value>=start&&value<=end;});}
        function drawEventTimeline(t){const {ctx,width:w,height:h}=canvasContext(eventTimeline,135),left=TIMELINE_LEFT,right=TIMELINE_RIGHT,top=6,bottom=22,plotW=w-left-right,plotH=h-top-bottom,{start,end}=timelineWindow(t),toX=v=>left+(v-start)/(end-start)*plotW,licks=[[D.invalidLicks,COLORS.invalid],[D.nonrewardedLicks,COLORS.nonrewarded],[D.rewardedLicks,COLORS.rewarded]];ctx.clearRect(0,0,w,h);ctx.save();rounded(ctx,left,top,plotW,plotH,6);ctx.clip();ctx.fillStyle='#F4F6F9';ctx.fillRect(left,top,plotW,plotH);const boutColors=D.boutColors||{};for(const bout of (D.bouts||[])){if(bout.e<start||bout.s>end)continue;const x0=toX(Math.max(bout.s,start)),x1=toX(Math.min(bout.e,end)),color=boutColors[bout.kind]||'#AEB8C4';ctx.globalAlpha=.14;ctx.fillStyle=color;ctx.fillRect(x0,top,Math.max(1,x1-x0),plotH);ctx.globalAlpha=.9;ctx.fillRect(x0,top+plotH-3,Math.max(1,x1-x0),3);}ctx.globalAlpha=1;ctx.lineCap='round';const lickTop=top+plotH*.42,lickBottom=top+plotH-8;for(const [values,color] of licks){ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();for(const v of visibleEvents(values,start,end,false)){const x=toX(v);ctx.moveTo(x,lickTop);ctx.lineTo(x,lickBottom);}ctx.stroke();}for(const item of visibleEvents(D.arrivals,start,end,true)){const x=toX(item.t);ctx.strokeStyle=COLORS.arrival;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x,top+9);ctx.lineTo(x,top+plotH-8);ctx.stroke();ctx.fillStyle=COLORS.arrival;ctx.beginPath();ctx.arc(x,top+7,3.2,0,Math.PI*2);ctx.fill();}ctx.restore();drawCursor(ctx,t,start,end,left,plotW,top,plotH);drawTimeLabels(ctx,start,end,left,plotW,h);}
        function drawNeuralTimeline(t){
          neuralViews.forEach(({canvas,activity})=>{
            const {ctx,width:w,height:h}=canvasContext(canvas,145),left=replayShell.classList.contains('compact')?54:TIMELINE_LEFT,right=TIMELINE_RIGHT,top=7,bottom=21,plotW=w-left-right,plotH=h-top-bottom,{start,end}=timelineWindow(t);
            ctx.clearRect(0,0,w,h);
            if(!activity.time.length){ctx.fillStyle='#8290A0';ctx.font='600 12px Inter, sans-serif';ctx.textAlign='center';ctx.fillText('Regional activity unavailable',w/2,h/2);return;}
            const names=Object.keys(activity.regions),time=activity.time,zMin=-5,zMax=5;
            ctx.strokeStyle='rgba(116,128,145,.15)';ctx.fillStyle='#8290A0';ctx.font='10px Inter, sans-serif';ctx.textAlign='right';
            for(let k=0;k<=2;k++){const value=zMax-(zMax-zMin)*k/2,y=top+plotH*k/2;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(left+plotW,y);ctx.stroke();ctx.fillText(value.toFixed(0),left-8,y+3);}
            names.forEach((name,index)=>{const values=activity.regions[name],i0=Math.max(0,lowerBound(time,start)-1),i1=Math.min(time.length-1,lowerBound(time,end)+1);ctx.beginPath();for(let i=i0;i<=i1;i++){const x=left+(time[i]-start)/(end-start)*plotW,value=Math.max(zMin,Math.min(zMax,values[i])),y=top+(zMax-value)/(zMax-zMin)*plotH;i===i0?ctx.moveTo(x,y):ctx.lineTo(x,y);}ctx.strokeStyle=(activity.regionColors||{})[name]||REGION_COLORS[index%REGION_COLORS.length];ctx.lineWidth=2.1;ctx.stroke();});
            drawCursor(ctx,t,start,end,left,plotW,top,plotH);drawTimeLabels(ctx,start,end,left,plotW,h);
          });
        }
        function drawSpikeProbes(t){
          spikeViews.forEach(({canvas,activity,probeIndex})=>{
            const {ctx,width:w,height:h}=canvasContext(canvas,270);
            ctx.clearRect(0,0,w,h);
            const names=Object.keys(activity.regions||{}),top=8,bottom=30,shankW=Math.max(30,Math.min(36,w*.38)),x=(w-shankW)/2,usable=h-top-bottom;
            ctx.save();ctx.shadowColor='rgba(72,184,208,.16)';ctx.shadowBlur=12;ctx.fillStyle='#152233';rounded(ctx,x,top,shankW,usable,7).fill();ctx.restore();
            ctx.strokeStyle='rgba(89,111,134,.55)';ctx.lineWidth=1;rounded(ctx,x+.5,top+.5,shankW-1,usable-1,7).stroke();
            if(!activity.time.length||!names.length)return;
            const index=Math.min(activity.time.length-1,Math.max(0,lowerBound(activity.time,t)));
            names.forEach((name,regionIndex)=>{
              const y=top+usable*regionIndex/names.length,segmentH=usable/names.length;
              const z=Math.max(-5,Math.min(5,Number(activity.regions[name][index])||0));
              const firingValues=(activity.firingRates||{})[name]||[],firingRate=Math.max(0,Number(firingValues[index])||0);
              const energy=Math.pow(Math.max(0,Math.min(1,(z-1.05)/3.95)),1.2),color=(activity.regionColors||{})[name]||REGION_COLORS[regionIndex%REGION_COLORS.length];
              const cadence=Math.max(.7,Math.min(12,firingRate)),pulse=.5+.5*Math.sin(2*Math.PI*t*cadence),light=energy*(.25+.75*pulse);
              ctx.save();ctx.globalAlpha=.08+.92*light;ctx.shadowColor=color;ctx.shadowBlur=light>0?5+38*light:0;ctx.fillStyle=color;rounded(ctx,x+3,y+2,shankW-6,Math.max(3,segmentH-4),4).fill();ctx.restore();
              ctx.strokeStyle='rgba(225,235,242,.20)';ctx.lineWidth=.7;
              for(let contact=1;contact<4;contact++){const cy=y+segmentH*contact/4;ctx.beginPath();ctx.moveTo(x+7,cy);ctx.lineTo(x+shankW-7,cy);ctx.stroke();}
              if(segmentH>18){
                ctx.fillStyle='rgba(231,238,244,.88)';ctx.font='700 8px Inter, sans-serif';
                ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(name,w/2,y+segmentH/2);
              }
            });
            ctx.fillStyle='#152233';ctx.beginPath();ctx.moveTo(x+shankW*.22,top+usable-1);ctx.lineTo(x+shankW*.78,top+usable-1);ctx.lineTo(x+shankW*.5,top+usable+10);ctx.closePath();ctx.fill();
          });
        }
        const atlasImages={};
        function atlasImage(url){
          if(!url)return null;if(atlasImages[url])return atlasImages[url];
          const image=new Image();image.onload=()=>render(currentTime);image.src=url;atlasImages[url]=image;return image;
        }
        function drawBrainAtlas(t){
          const {ctx,width:w,height:h}=canvasContext(atlasCanvas,270),slices=((D.atlasSlices||{}).slices||[]);
          ctx.clearRect(0,0,w,h);if(!slices.length)return;
          const slice=slices[Math.max(0,Math.min(slices.length-1,Number(atlasSlider.value)))],atlasTop=6,atlasBottom=20,scale=Math.min(w/274,(h-atlasTop-atlasBottom)/192),drawW=274*scale,drawH=192*scale,drawX=replayShell.classList.contains('compact')&&!replayShell.classList.contains('behavior-only')?Math.min(4,Math.max(0,w-drawW)):(w-drawW)/2,drawY=atlasTop+(h-atlasTop-atlasBottom-drawH)/2;
          const base=atlasImage(slice.base);if(base&&base.complete)ctx.drawImage(base,drawX,drawY,drawW,drawH);
          Object.values(slice.masks||{}).forEach(url=>{
            const mask=atlasImage(url);if(!mask||!mask.complete)return;
            ctx.save();ctx.globalAlpha=.10;ctx.drawImage(mask,drawX,drawY,drawW,drawH);ctx.restore();
          });
          (D.probeActivities||[]).forEach((activity,probeIndex)=>{
            if(!activity.time.length)return;
            const index=Math.min(activity.time.length-1,Math.max(0,lowerBound(activity.time,t)));
            Object.keys(activity.regions||{}).forEach(name=>{
              const mask=atlasImage((slice.masks||{})[name]);if(!mask||!mask.complete)return;
              const z=Math.max(-5,Math.min(5,Number(activity.regions[name][index])||0));
              const rates=(activity.firingRates||{})[name]||[],rate=Math.max(0,Number(rates[index])||0);
              const energy=Math.pow(Math.max(0,Math.min(1,(z+.10)/4.90)),.82),rawPulse=.5+.5*Math.sin(2*Math.PI*t*Math.max(.7,Math.min(12,rate))),pulse=Math.pow(rawPulse,1.45);
              const light=energy*(.08+.92*pulse);ctx.save();ctx.globalCompositeOperation='screen';ctx.globalAlpha=.16+.84*light;ctx.shadowColor='#FFFFFF';ctx.shadowBlur=14+56*light;ctx.drawImage(mask,drawX,drawY,drawW,drawH);if(light>.30){ctx.globalAlpha=.30+.50*light;ctx.shadowBlur=24+64*light;ctx.drawImage(mask,drawX,drawY,drawW,drawH);}if(light>.68){ctx.globalAlpha=.22*light;ctx.drawImage(mask,drawX,drawY,drawW,drawH);}ctx.restore();
            });
          });
          ctx.fillStyle='#A9B8C8';ctx.font='600 9px Inter, sans-serif';ctx.textAlign='center';ctx.fillText('AP plane '+slice.index,w/2,h-5);
        }
        function updateMetrics(t,sample) {
          const active=activeSiteAt(t), sitePos=D.sitePositions[active] ?? NaN, rawDistance=Math.abs(sample.position-sitePos), distance=Number.isFinite(rawDistance)?Math.min(rawDistance,(D.positionMax-D.positionMin)-rawDistance):NaN;
          byId('speedNow').textContent=sample.speed.toFixed(1);byId('speedMean').textContent=rollingSpeed(t).toFixed(1);byId('positionNow').textContent=sample.position.toFixed(1);
          byId('targetDistance').textContent=Number.isFinite(distance)?distance.toFixed(1)+' cm from target site':'—';
          byId('boutNow').textContent=sample.bout>0?sample.bout:'—';byId('boutProgress').textContent=Math.round(100*t/D.duration)+'% of session';
          byId('siteNow').textContent='Site '+String.fromCharCode(65+active);byId('sitePosition').textContent=Number.isFinite(sitePos)?sitePos.toFixed(0)+' cm · target':'—';
          byId('timeNow').textContent=formatTime(t);byId('percentNow').textContent=Math.round(100*t/D.duration)+'% complete';
          let state='Running', color=COLORS.arrival;
          if(eventNear(D.rewardedLicks,t,.24)){state='Rewarded lick';color=COLORS.rewarded;}
          else if(eventNear(D.nonrewardedLicks,t,.24)){state='Non-rewarded lick';color=COLORS.nonrewarded;}
          else if(eventNear(D.invalidLicks,t,.24)){state='Invalid lick';color=COLORS.invalid;}
          else if(eventNear(D.arrivals,t,.45,true)){state='Arrival (site entry)';color=COLORS.arrival;}
          else if(Number.isFinite(distance)&&distance<7){state='On site';color='#66798C';}
          else if(sample.speed<1){state='Paused';color='#8290A0';}
          const pill=byId('stateNow');pill.textContent=state;pill.style.background=color;
        }
        function render(t) {
          const sample=sampleAt(t);
          drawScene(t,sample);drawSpikeProbes(t);drawBrainAtlas(t);drawSpeedTimeline(t);drawEventTimeline(t);drawNeuralTimeline(t);
          scrubber.value=t;byId('clock').textContent=formatTime(t)+' / '+formatTime(D.duration);
          if(performance.now()>toastUntil)toast.classList.remove('show');
        }
        function tick(stamp) {
          if(!playing)return;if(frameStamp===null)frameStamp=stamp;
          const elapsed=(stamp-frameStamp)/1000;frameStamp=stamp;previousTime=currentTime;currentTime=Math.min(D.duration,currentTime+elapsed*Number(playbackRate.value));
          flashEvents(previousTime,currentTime);render(currentTime);
          if(currentTime>=D.duration){playing=false;playButton.textContent='▶';frameStamp=null;return;}
          requestAnimationFrame(tick);
        }
        playButton.addEventListener('click',()=>{if(currentTime>=D.duration)currentTime=0;playing=!playing;playButton.textContent=playing?'❚❚':'▶';frameStamp=null;if(playing)requestAnimationFrame(tick);});
        scrubber.addEventListener('input',()=>{previousTime=currentTime;currentTime=Number(scrubber.value);frameStamp=null;render(currentTime);});
        atlasSlider.addEventListener('input',()=>render(currentTime));
        window.addEventListener('keydown',event=>{if(event.code==='Space'){event.preventDefault();playButton.click();}});
        window.addEventListener('resize',()=>render(currentTime));
        render(0);
      </script>
    </body>
    </html>
    """
    return (
        template.replace("__DATA__", replay_json)
        .replace("__VIDEO_CONTROLS__", controls if behavior_only or compact else "")
        .replace("__GLOBAL_CONTROLS__", "" if behavior_only or compact else controls)
        .replace("__MOUSE__", safe_mouse)
        .replace("__DATE__", safe_date)
        .replace("__MODE_CLASS__", ("behavior-only" if behavior_only else "") + (" compact" if compact else ""))
    )


def _behavior_date_colors(count):
    """Chronological blue-to-red scale used without a space-hungry date legend."""
    if count <= 0:
        return []
    date_cmap = LinearSegmentedColormap.from_list(
        "behavior_date_gradient", ["#246BCE", "#7A58A8", "#D94A55"]
    )
    return [to_hex(date_cmap(index / max(1, count - 1))) for index in range(count)]


def _finish_behavior_plot(figure, height=390, margin=None, showlegend=False):
    figure = style_detail_figure(figure, height=height)
    figure.update_layout(
        margin=margin or {"l": 54, "r": 24, "t": 16, "b": 48},
        showlegend=showlegend,
        hovermode="closest",
        legend={
            "orientation": "h", "yanchor": "bottom", "y": 1.01,
            "xanchor": "left", "x": 0, "font": {"size": 10}, "title": None,
        },
    )
    figure.update_xaxes(
        showline=True, linecolor="#C5D0DA", linewidth=1,
        ticks="outside", tickcolor="#C5D0DA", gridcolor="rgba(116,128,145,.16)",
    )
    figure.update_yaxes(
        showline=True, linecolor="#C5D0DA", linewidth=1,
        ticks="outside", tickcolor="#C5D0DA", gridcolor="rgba(116,128,145,.16)",
    )
    return figure


def _valid_failure_values(row):
    values = np.asarray(compute_failures(row), dtype=float)
    valid = valid_bout_mask_from_row(row, target_len=len(values))
    values = values[valid]
    return values[np.isfinite(values) & (values > 0)]


def _failure_distribution_figure(values, max_x=None):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    max_x = int(max_x or min(50, max(5, np.nanmax(values))))
    x = np.arange(1, max_x + 1)
    counts = np.bincount(np.rint(values).astype(int), minlength=max_x + 1)[1:max_x + 1]
    probability = counts / counts.sum() if counts.sum() else counts.astype(float)
    smooth = gaussian_filter1d(probability.astype(float), sigma=1.0)
    figure = go.Figure()
    figure.add_trace(go.Bar(
        x=x, y=probability, marker={"color": "#68AACA", "cornerradius": 5,
        "line": {"width": 0}}, name="Observed",
        hovertemplate="%{x} failures<br>%{y:.3f} probability<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=x, y=smooth, mode="lines", line={"color": BEHAVIOR_PLOT_COLORS["blue"], "width": 2.6},
        fill="tozeroy", fillcolor="rgba(39,141,187,.14)", name="Smoothed",
        hovertemplate="%{x} failures<br>%{y:.3f} smoothed probability<extra></extra>",
    ))
    figure.update_xaxes(title="Consecutive failures", range=[.5, max_x + .5])
    figure.update_yaxes(title="Probability", rangemode="tozero")
    return _finish_behavior_plot(figure, height=380, showlegend=False)


def build_behavior_plot(mouse_frame: pd.DataFrame, plot_name: str, session_key=None):
    mouse_df = mouse_frame.copy().sort_values("Date")
    mouse_df["SessionIndex"] = np.arange(1, len(mouse_df) + 1)
    dates = mouse_df["Date"].dt.strftime("%Y-%m-%d")

    if plot_name == "protocol_strip":
        counts = mouse_df["Protocol"].dropna().astype(int).value_counts().reindex([1, 2, 3, 4], fill_value=0)
        figure = go.Figure()
        for protocol in [1, 2, 3, 4]:
            if counts[protocol]:
                figure.add_trace(go.Bar(
                    x=[int(counts[protocol])], y=["Sessions"], orientation="h",
                    name=PROTOCOL_LABELS[protocol], marker={"color": BEHAVIOR_PROTOCOL_COLORS[protocol], "cornerradius": 8},
                    text=[f"{PROTOCOL_LABELS[protocol]} · {int(counts[protocol])}"], textposition="inside",
                    hovertemplate=f"{PROTOCOL_LABELS[protocol]}<br>{int(counts[protocol])} sessions<extra></extra>",
                ))
        figure.update_layout(barmode="stack", bargap=.42)
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        return _finish_behavior_plot(figure, height=150, margin={"l": 18, "r": 18, "t": 8, "b": 8}, showlegend=False)

    if plot_name in {"bout_count_rewards", "stacked_lick_counts"}:
        x = mouse_df["SessionIndex"]
        custom = np.column_stack([dates, mouse_df["Protocol"].fillna(0).astype(int)])
        figure = go.Figure()
        if plot_name == "bout_count_rewards":
            valid = mouse_df.apply(count_valid_bouts, axis=1)
            rewarded = pd.to_numeric(mouse_df["Number of Rewarded Licks"], errors="coerce").fillna(0)
            figure.add_trace(go.Scatter(x=x, y=valid, mode="lines+markers", name="Valid bouts",
                line={"color": NAVY, "width": 2.5}, marker={"size": 7}, customdata=custom,
                hovertemplate="%{customdata[0]}<br>%{y} valid bouts<extra></extra>"))
            figure.add_trace(go.Scatter(x=x, y=rewarded, mode="lines+markers", name="Rewarded licks",
                line={"color": BEHAVIOR_PLOT_COLORS["green"], "width": 2.3}, marker={"size": 7, "symbol": "square"}, customdata=custom,
                hovertemplate="%{customdata[0]}<br>%{y} rewarded licks<extra></extra>"))
            figure.update_yaxes(title="Count")
        else:
            groups = [
                ("Rewarded", "rewarded", BEHAVIOR_PLOT_COLORS["green"]),
                ("Non-rewarded", "non_rewarded", BEHAVIOR_PLOT_COLORS["orange"]),
                ("Invalid", "invalid", BEHAVIOR_PLOT_COLORS["gray"]),
            ]
            for label, kind, color in groups:
                values = [count_licks(row, kind) for _, row in mouse_df.iterrows()]
                figure.add_trace(go.Bar(x=x, y=values, name=label, marker={"color": color, "cornerradius": 5}, customdata=custom,
                    hovertemplate="%{customdata[0]}<br>%{y} " + label.lower() + " licks<extra></extra>"))
            figure.update_layout(barmode="stack", bargap=.30)
            figure.update_yaxes(title="Licks")
        figure.update_xaxes(title="Training session", tickmode="array", tickvals=x, ticktext=x)
        return _finish_behavior_plot(figure, height=400, showlegend=True)

    if plot_name == "training_outcomes":
        x = mouse_df["SessionIndex"].to_numpy()
        custom = np.column_stack([dates, mouse_df["Protocol"].fillna(0).astype(int)])
        valid = mouse_df.apply(count_valid_bouts, axis=1).to_numpy(dtype=float)
        rewarded = pd.to_numeric(mouse_df["Number of Rewarded Licks"], errors="coerce").fillna(0).to_numpy(dtype=float)
        duration_minutes = pd.to_numeric(
            mouse_df.get("Session Dur"), errors="coerce"
        ).to_numpy(dtype=float) / 60.0
        rewarded_per_minute = np.divide(
            rewarded, duration_minutes,
            out=np.full_like(rewarded, np.nan, dtype=float),
            where=np.isfinite(duration_minutes) & (duration_minutes > 0),
        )
        protocols = mouse_df["Protocol"].fillna(0).astype(int).to_numpy()
        figure = make_subplots(
            rows=1, cols=2,
            horizontal_spacing=.10,
        )
        metrics = [
            (valid, "Valid bouts", "Bouts", ""),
            (rewarded_per_minute, "Rewarded licks / min", "Rewarded licks / min", " / min"),
        ]
        for column, (values, label, axis_title, value_suffix) in enumerate(metrics, start=1):
            for protocol in [2, 3, 4]:
                keep = (protocols == protocol) & np.isfinite(values)
                if not keep.any():
                    continue
                figure.add_trace(go.Scatter(
                    x=x[keep], y=values[keep], mode="markers",
                    name=PROTOCOL_LABELS[protocol], legendgroup=f"protocol-{protocol}",
                    showlegend=column == 1,
                    marker={
                        "size": 9, "color": BEHAVIOR_PROTOCOL_COLORS[protocol],
                        "line": {"color": PANEL_BG, "width": 1.2},
                    },
                    customdata=custom[keep],
                    hovertemplate=(
                        "%{customdata[0]}<br>" + PROTOCOL_LABELS[protocol]
                        + "<br>%{y:.1f}" + value_suffix + "<extra></extra>"
                    ),
                ), row=1, col=column)
            for trend in stage_trend_traces(x, values, protocols):
                trend.showlegend = column == 1
                figure.add_trace(trend, row=1, col=column)
            figure.update_xaxes(
                title="Training session", range=[.5, max(1.5, len(x) + .5)],
                row=1, col=column,
            )
            figure.update_yaxes(
                title=axis_title, rangemode="tozero", row=1, col=column,
            )
        figure = _finish_behavior_plot(
            figure, height=420, showlegend=True,
            margin={"l": 54, "r": 22, "t": 18, "b": 88},
        )
        figure.update_layout(
            legend={
                "orientation": "h", "yanchor": "top", "y": -.20,
                "xanchor": "center", "x": .5, "font": {"size": 10}, "title": None,
            }
        )
        return figure

    if plot_name == "histogram_kde_failures":
        arrays = [
            _valid_failure_values(row)
            for _, row in mouse_df[(mouse_df["Protocol"] == 3) & (mouse_df["Proba_val"] == .30)].iterrows()
            if count_correct_bouts(row) >= MIN_TASK_CORRECT_BOUTS
        ]
        arrays = [values for values in arrays if len(values)]
        return _failure_distribution_figure(np.concatenate(arrays) if arrays else np.array([]))

    if plot_name == "kde_failures_by_session":
        sessions = mouse_df[(mouse_df["Protocol"] == 3) & (mouse_df["Proba_val"] == .30)]
        valid_sessions = []
        for _, row in sessions.iterrows():
            if count_correct_bouts(row) < MIN_TASK_CORRECT_BOUTS:
                continue
            values = _valid_failure_values(row)
            if len(values) < 2 or len(np.unique(values)) < 2:
                continue
            valid_sessions.append((row["Date"], values))
        if not valid_sessions:
            return None
        figure = go.Figure()
        xs = np.linspace(0, 30, 240)
        colors = _behavior_date_colors(len(valid_sessions))
        for index, (date, values) in enumerate(valid_sessions):
            kde = gaussian_kde(values); kde.set_bandwidth(kde.factor * .8)
            figure.add_trace(go.Scatter(x=xs, y=kde(xs), mode="lines", name=pd.Timestamp(date).strftime("%Y-%m-%d"),
                line={"color": colors[index], "width": 2.5}, showlegend=False,
                hovertemplate="%{x:.1f} consecutive failures<br>%{y:.3f} density<extra></extra>"))
        figure.update_xaxes(title="Consecutive failures", range=[0, 30])
        figure.update_yaxes(title="Density", rangemode="tozero")
        return _finish_behavior_plot(figure, height=380, showlegend=False, margin={"l": 54, "r": 20, "t": 18, "b": 48})

    if plot_name == "regression":
        sessions = mouse_df[(mouse_df["Protocol"] == 3) & (mouse_df["Proba_val"] == .30)]
        records = []
        for _, row in sessions.iterrows():
            correct_bouts = count_correct_bouts(row)
            if correct_bouts < MIN_TASK_CORRECT_BOUTS:
                continue
            failures = np.asarray(compute_failures(row), dtype=float)
            rewards = np.asarray(count_reward_per_bout(row), dtype=float)
            count = min(len(failures), len(rewards)); failures, rewards = failures[:count], rewards[:count]
            keep = valid_bout_mask_from_row(row, target_len=count) & np.isfinite(failures) & np.isfinite(rewards) & (failures > 0) & (failures <= 30) & (rewards <= 7)
            if keep.sum() < 2 or len(np.unique(rewards[keep])) < 2: continue
            model = LinearRegression().fit(rewards[keep, None], failures[keep])
            records.append((pd.Timestamp(row["Date"]), correct_bouts, float(model.coef_[0]), float(model.intercept_), float(failures[keep].mean())))
        if not records: return None
        figure = make_subplots(rows=1, cols=3, horizontal_spacing=.09)
        line_x = np.linspace(1, 7, 80); colors = _behavior_date_colors(len(records))
        for index, (date, count, slope, intercept, mean) in enumerate(records):
            figure.add_trace(go.Scatter(x=line_x, y=slope*line_x+intercept, mode="lines", name=date.strftime("%Y-%m-%d"),
                line={"color": colors[index], "width": 2.3}, showlegend=False,
                hovertemplate=date.strftime("%Y-%m-%d") + "<br>%{x:.1f} rewards<br>%{y:.2f} consecutive failures<extra></extra>"), row=1, col=1)
        labels = [record[0].strftime("%m-%d") for record in records]; indexes = np.arange(len(records)); slopes = np.array([r[2] for r in records]); means = np.array([r[4] for r in records])
        for column, values in [(2, slopes), (3, means)]:
            trend = fit_exponential_trend_with_band(values)
            if trend is not None:
                figure.add_trace(go.Scatter(
                    x=trend["x_smooth"], y=trend["y_lower"], mode="lines",
                    line={"width": 0}, hoverinfo="skip", showlegend=False,
                ), row=1, col=column)
                figure.add_trace(go.Scatter(
                    x=trend["x_smooth"], y=trend["y_upper"], mode="lines",
                    line={"width": 0}, fill="tonexty",
                    fillcolor="rgba(128,99,154,.14)", hoverinfo="skip", showlegend=False,
                ), row=1, col=column)
                figure.add_trace(go.Scatter(
                    x=trend["x_smooth"], y=trend["y_smooth"], mode="lines",
                    line={"color": BEHAVIOR_PLOT_COLORS["violet"], "width": 2.4},
                    hoverinfo="skip", showlegend=False,
                ), row=1, col=column)
            figure.add_trace(go.Scatter(
                x=indexes, y=values, mode="markers", showlegend=False,
                marker={"color": NAVY, "size": 7},
                customdata=labels,
                hovertemplate="%{customdata}<br>%{y:.2f}<extra></extra>",
            ), row=1, col=column)
            figure.update_xaxes(tickmode="array", tickvals=indexes, ticktext=labels, tickangle=-35, row=1, col=column)
        figure.update_xaxes(title="Reward count", range=[1, 7], row=1, col=1); figure.update_yaxes(title="Consecutive failures", row=1, col=1)
        figure.update_yaxes(title="Linear slope", row=1, col=2); figure.update_yaxes(title="Mean consecutive failures", row=1, col=3)
        return _finish_behavior_plot(figure, height=410, showlegend=False, margin={"l": 54, "r": 24, "t": 58, "b": 64})

    date_iso, version = session_key
    rows = mouse_df[(mouse_df["Date"].dt.strftime("%Y-%m-%d") == date_iso) & (mouse_df["Version"].astype(str) == str(version))]
    if rows.empty: return None
    row = rows.iloc[0]
    return build_behavior_session_plot(row, plot_name)


def build_behavior_session_plot(row, plot_name):
    """Render session plots from the exact selected behavior row."""
    if isinstance(row, dict):
        row = pd.Series(row, dtype=object)
    if plot_name == "session_failure_distribution":
        _, failures, _ = prepare_session_arrays(row, reward_cut=7)
        return _failure_distribution_figure(failures, max_x=25)
    if plot_name == "session_rewards_failures":
        rewards, failures, _ = prepare_session_arrays(row, reward_cut=7)
        reward_bins = np.sort(np.unique(rewards.astype(int)))
        means = np.array([failures[rewards == reward].mean() for reward in reward_bins])
        stds = np.array([failures[rewards == reward].std() for reward in reward_bins])
        counts = np.array([np.sum(rewards == reward) for reward in reward_bins])
        figure = go.Figure()
        if len(reward_bins):
            lower = np.maximum(1, means - stds)
            upper = means + stds
            figure.add_trace(go.Scatter(
                x=reward_bins, y=lower, mode="lines", line={"width": 0},
                hoverinfo="skip", showlegend=False,
            ))
            figure.add_trace(go.Scatter(
                x=reward_bins, y=upper, mode="lines", line={"width": 0},
                fill="tonexty", fillcolor="rgba(75,145,181,.16)",
                hoverinfo="skip", showlegend=False,
            ))
            figure.add_trace(go.Scatter(
                x=reward_bins, y=means, mode="lines+markers", showlegend=False,
                line={"color": BEHAVIOR_PLOT_COLORS["blue"], "width": 2.5},
                marker={"color": PANEL_BG, "line": {"color": BEHAVIOR_PLOT_COLORS["blue"], "width": 2}, "size": 8},
                customdata=np.column_stack((stds, counts)),
                hovertemplate="%{x:.0f} rewards<br>%{y:.2f} mean failures<br>±%{customdata[0]:.2f} SD<br>n=%{customdata[1]:.0f}<extra></extra>",
            ))
        figure.update_xaxes(title="Consecutive rewards", dtick=1, range=[.8, 7.2])
        figure.update_yaxes(title="Consecutive failures", rangemode="tozero")
        return _finish_behavior_plot(figure, height=390)
    if plot_name == "session_timeline":
        data = extract_bout_timeline_data(row)
        if data is None: return None
        outcome = np.asarray(data["outcome"], dtype=str)
        starts = np.asarray(data["t_start"], dtype=float)
        ends = np.asarray(data["t_end"], dtype=float)
        counts = np.column_stack((
            np.nan_to_num(np.asarray(data["rewarded"], dtype=float)),
            np.nan_to_num(np.asarray(data["non_rewarded"], dtype=float)),
        ))
        # One vertical tick per bout, at site arrival (end of the preceding travel epoch).
        arrivals_by_index = arrivals_from_traveling_epochs(row.get("Traveling Epochs"), int(data["bout_index"].max()) + 1)
        arrivals = arrivals_by_index[data["bout_index"]]
        arrivals = np.where(np.isfinite(arrivals), arrivals, starts)
        figure = go.Figure()
        for label in ("Correct", "Error", "Missed", "Manual reward", "Unclassified"):
            visible = outcome == label
            if not visible.any():
                continue
            color = BOUT_OUTCOME_COLORS[label]
            x = arrivals[visible]
            figure.add_trace(go.Scatter(
                x=np.column_stack((x, x, np.full_like(x, np.nan))).ravel(),
                y=np.tile([0., 1., np.nan], len(x)),
                mode="lines", line={"color": color, "width": 1.2},
                name=f"{label} bout", legendgroup=label, hoverinfo="skip",
            ))
            figure.add_trace(go.Scatter(
                x=x, y=np.full(len(x), .5), mode="markers", showlegend=False, legendgroup=label,
                marker={"color": color, "opacity": 0, "size": 14},
                customdata=np.column_stack((data["bout_id"][visible], x, ends[visible], counts[visible])),
                hovertemplate=("Bout %{customdata[0]} | " + label + " bout<br>Arrival %{customdata[1]:.1f} s"
                               "<br>%{customdata[3]:.0f} rewarded, %{customdata[4]:.0f} non-rewarded licks<extra></extra>"),
            ))
        figure.update_yaxes(visible=False, range=[0, 1], fixedrange=True)
        figure.update_xaxes(title="Recording time (s)", showgrid=False)
        figure = _finish_behavior_plot(
            figure, height=350, showlegend=True,
            margin={"l": 18, "r": 18, "t": 36, "b": 50},
        )
        figure.update_layout(legend={"orientation": "h", "y": 1.02, "x": 0, "xanchor": "left", "yanchor": "bottom"})
        return figure
    raise ValueError(f"Unknown plot: {plot_name}")


def behavior_session_info_values(row):
    """Identical session summaries for Behavior Sessions and Ephys Replay."""
    duration = pd.to_numeric(row.get("Session Dur"), errors="coerce")
    minutes = float(duration) / 60 if pd.notna(duration) else np.nan
    valid = int(count_valid_bouts(row))
    total = pd.to_numeric(row.get("Number of Bouts"), errors="coerce")
    total = int(total) if pd.notna(total) else 0
    rewarded = pd.to_numeric(row.get("Number of Rewarded Licks"), errors="coerce")
    rewarded = float(rewarded) if pd.notna(rewarded) else 0.
    correct = count_correct_bouts(row)
    protocol = pd.to_numeric(row.get("Protocol"), errors="coerce")
    return [
        ("PROTOCOL", PROTOCOL_LABELS.get(int(protocol), "-") if pd.notna(protocol) else "-"),
        ("PROBABILITIES", row.get("Probas", "-")),
        ("DURATION", f"{minutes:.1f} min" if np.isfinite(minutes) else "-"),
        ("VALID BOUTS", f"{valid} / {total}"),
        ("ERROR BOUT RATE", f"{100 * (1 - correct / valid):.1f}%" if valid else "-"),
        ("REWARDED LICKS / MIN", f"{rewarded / minutes:.2f}" if minutes > 0 else "-"),
    ]
