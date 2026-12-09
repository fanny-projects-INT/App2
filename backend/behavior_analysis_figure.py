"""Behavior analysis figure for the React app (style pass, 2026-12-03).

Reuses the data of the behavior progression plots (``training_outcomes``,
``histogram_kde_failures``, ``kde_failures_by_session``, ``regression``) and
lays them out with the app's visual language. Adds an "Error bout rate" panel:
error / valid = 1 - correct / valid bouts for the same sessions as the valid-bouts panel.
Bout definitions are in dashboard/plots/behavior.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.behavior import combined_failure_figure
from dashboard.plots.behavior import PROTOCOL_LABELS, count_valid_bouts, count_correct_bouts
from dashboard.plots.behavior_figures import stage_trend_traces

STAGE_BY_LABEL = {label: code for code, label in PROTOCOL_LABELS.items()}

FONT = "Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
INK = "#16202b"
INK_2 = "#4a5663"
INK_3 = "#7b8691"
GRID = "#eef0f3"
LINE = "#d3d8de"
TREND = "#16202b"

# (source plot, source axis index, row, first column, column span, title)
PANELS = [
    ("training_outcomes", 1, 1, 1, 4, "Valid bouts"),
    ("training_outcomes", 2, 1, 5, 4, "Rewarded licks / min"),
    ("valid_rate", 1, 1, 9, 4, "Error bout rate"),
    ("combined_failures", 1, 2, 1, 3, "Consecutive failure distribution"),
    ("regression", 1, 2, 4, 3, "Rewards vs consecutive failures"),
    ("regression", 3, 2, 7, 3, "Mean consecutive failures"),
    ("regression", 2, 2, 10, 3, "Linear slope"),
]


def _axis_traces(figure: go.Figure | None, axis_index: int) -> list:
    if figure is None:
        return []
    suffix = "" if axis_index == 1 else str(axis_index)
    return [
        trace for trace in figure.data
        if (trace.xaxis or "x") == "x" + suffix
        and any(values is not None and len(values) for values in (trace.x, trace.y))
    ]


def session_valid_rates(frame: pd.DataFrame) -> dict[int, float]:
    """1 - correct / valid bouts (>= 1 lick), i.e. error rate, per SessionIndex, numbered exactly like training_outcomes."""
    ordered = frame.copy().sort_values("Date")
    correct = ordered.apply(count_correct_bouts, axis=1).to_numpy(dtype=float)  # True in "Correct Bouts"
    valid = ordered.apply(count_valid_bouts, axis=1).to_numpy(dtype=float)
    # Shown as the error rate: 1 - correct / valid = error bouts / valid bouts.
    rates = 1 - np.divide(correct, valid, out=np.full_like(correct, np.nan), where=valid > 0)
    return {index + 1: float(rate) for index, rate in enumerate(rates) if np.isfinite(rate)}


def valid_rate_figure(training_outcomes: go.Figure | None, frame: pd.DataFrame) -> go.Figure | None:
    """Same sessions, colours and hover dates as the valid-bouts panel; y = valid / total bouts (%)."""
    rates = session_valid_rates(frame)
    figure = go.Figure()
    xs: list[float] = []
    ys: list[float] = []
    stages: list[int] = []
    for trace in _axis_traces(training_outcomes, 1):
        if "markers" not in (trace.mode or ""):
            continue
        keep = [index for index, x in enumerate(trace.x) if int(x) in rates]
        if not keep:
            continue
        x = [trace.x[index] for index in keep]
        y = [100 * rates[int(trace.x[index])] for index in keep]
        custom = [trace.customdata[index] for index in keep] if trace.customdata is not None else None
        figure.add_trace(go.Scatter(
            x=x, y=y, mode="markers", name=trace.name, marker=trace.marker, customdata=custom,
            hovertemplate="%{customdata[0]}<br>" + str(trace.name) + "<br>%{y:.0f}% error bouts<extra></extra>",
        ))
        xs += [float(value) for value in x]
        ys += y
        stages += [STAGE_BY_LABEL.get(str(trace.name), 0)] * len(x)
    if not xs:
        return None
    for trend in stage_trend_traces(xs, ys, stages):
        figure.add_trace(trend)
    figure.update_yaxes(autorange=True, ticksuffix="%")  # auto scale (2026-12-04), was range=[0, 105]
    figure.update_xaxes(range=[.5, max(xs) + .5])
    return figure


def behavior_analysis_figure(plots: dict, frame: pd.DataFrame) -> go.Figure:
    plots = dict(plots)
    plots["combined_failures"] = combined_failure_figure(plots)
    plots["valid_rate"] = valid_rate_figure(plots.get("training_outcomes"), frame)

    specs = [[None] * 12, [None] * 12]
    titles_by_cell = {}
    for name, axis_index, row, col, span, title in PANELS:
        specs[row - 1][col - 1] = {"colspan": span}
        titles_by_cell[(row, col)] = title if _axis_traces(plots.get(name), axis_index) else ""
    titles = [titles_by_cell[cell] for cell in sorted(titles_by_cell)]
    figure = make_subplots(rows=2, cols=12, specs=specs, subplot_titles=titles,
                           horizontal_spacing=.055, vertical_spacing=.2)

    for name, axis_index, row, col, span, title in PANELS:
        source = plots.get(name)
        traces = _axis_traces(source, axis_index)
        for trace in traces:
            payload = trace.to_plotly_json()
            payload.pop("xaxis", None)
            payload.pop("yaxis", None)
            payload["showlegend"] = False
            if payload.get("type") == "scatter":
                mode = payload.get("mode") or ""
                marker = payload.get("marker") or {}
                if "markers" in mode:
                    marker = payload.setdefault("marker", {})
                    big = name in ("training_outcomes", "valid_rate")
                    marker["size"] = 7 if big else min(marker.get("size", 5) if isinstance(marker.get("size"), (int, float)) else 5, 5)
                    marker["line"] = {"color": "#ffffff", "width": 1}
                line = payload.get("line") or {}
                if str(payload.get("name", "")).endswith(" trend"):
                    payload["line"] = {**line, "width": 2}
                elif mode == "lines" and name in ("training_outcomes", "valid_rate"):
                    payload["line"] = {**line, "color": TREND, "width": 1.6}
                elif line.get("width", 0) > 0:
                    line["width"] = min(line["width"], 2 if line.get("dash") == "dash" else 1.4)
                    if line.get("color") in ("#111111", "#24364B", "#24364b"):
                        line["color"] = TREND
            figure.add_trace(payload, row=row, col=col)

        if source is not None:
            suffix = "" if axis_index == 1 else str(axis_index)
            for direction in ("x", "y"):
                axis = source.layout[direction + "axis" + suffix].to_plotly_json()
                for key in ("domain", "anchor", "matches", "overlaying", "position", "scaleanchor", "title"):
                    axis.pop(key, None)
                if axis.get("tickmode") == "array" and len(axis.get("tickvals", [])) > 5:
                    indexes = sorted({round(i * (len(axis["tickvals"]) - 1) / 4) for i in range(5)})
                    axis["tickvals"] = [axis["tickvals"][i] for i in indexes]
                    if "ticktext" in axis:
                        axis["ticktext"] = [axis["ticktext"][i] for i in indexes]
                if direction == "x" and name == "regression" and axis_index in (2, 3):
                    axis.update(showticklabels=False, ticks="")
                update = figure.update_xaxes if direction == "x" else figure.update_yaxes
                update(axis, row=row, col=col)
        if name in ("training_outcomes", "valid_rate"):
            figure.update_xaxes(title={"text": "Training session"}, row=row, col=col)
        if not traces:
            figure.update_xaxes(visible=False, row=row, col=col)
            figure.update_yaxes(visible=False, row=row, col=col)

    figure.update_xaxes(
        showgrid=False, showline=True, linecolor=LINE, linewidth=1, ticks="outside", ticklen=3, tickcolor=LINE,
        tickfont={"family": FONT, "size": 11, "color": INK_3}, title_font={"family": FONT, "size": 11, "color": INK_3},
        nticks=6, tickangle=0, zeroline=False, automargin=True,
    )
    figure.update_yaxes(
        showgrid=True, gridcolor=GRID, gridwidth=1, showline=False, ticks="", ticklen=0,
        tickfont={"family": FONT, "size": 11, "color": INK_3}, nticks=5, zeroline=False, automargin=True,
    )

    if _axis_traces(plots.get("combined_failures"), 1):
        figure.add_annotation(
            xref="x4 domain", yref="y4 domain", x=1, y=1, xanchor="right", yanchor="top", showarrow=False,
            text='<span style="color:#246BCE">Earlier</span> → <span style="color:#D94A55">Latest</span>'
                 f'<br><span style="color:{INK}">┄ All sessions</span>',
            align="right", font={"family": FONT, "size": 11, "color": INK_2}, bgcolor="rgba(255,255,255,.85)", borderpad=2,
        )
    # Panel titles: left-aligned, same type as the app's section headings.
    for annotation in figure.layout.annotations:
        if annotation.text in titles and annotation.text:
            annotation.update(font={"family": FONT, "size": 13, "color": INK, "weight": 600},
                              xanchor="left", align="left", yshift=10)
    for name, axis_index, row, col, span, title in PANELS:
        left = figure.get_subplot(row, col).xaxis.domain[0]
        for annotation in figure.layout.annotations:
            if annotation.text == title and title:
                annotation.update(x=left)

    figure.update_layout(
        height=600, margin={"l": 8, "r": 8, "t": 36, "b": 8},
        showlegend=False, hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "size": 11, "color": INK_2},
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": LINE, "font": {"family": FONT, "size": 12, "color": INK}},
    )
    return figure


# --- One figure per panel, for the card layout (2026-12-04) -------------------------------
# Each entry: key, section, source plot, source axis index, title, subtitle, x title, y title.
PANEL_CARDS = [
    ("valid_bouts", "progression", "training_outcomes", 1, "Valid bouts",
     "Bouts with at least one lick at the site (correct + error), per training session", "Training session", "Valid bouts"),
    ("licks", "progression", "training_outcomes", 2, "Rewarded licks / min",
     "Rewarded licks per minute, per training session", "Training session", "Licks / min"),
    ("valid_rate", "progression", "valid_rate", 1, "Error bout rate",
     "Error / valid bouts (licked without deactivating the site), per training session", "Training session", "Error bouts"),
    ("failure_distribution", "failures", "combined_failures", 1, "Consecutive failure distribution",
     "How many failures in a row, per session and overall", "Consecutive failures", "Density"),
    ("rewards_vs_failures", "failures", "regression", 1, "Rewards vs consecutive failures",
     "Linear fit per session: consecutive failures as rewards accumulate", "Reward count", "Consecutive failures"),
    ("mean_failures", "failures", "regression", 3, "Mean consecutive failures",
     "Average run of failures per session, with trend", "Session date", "Mean failures"),
    ("slope", "failures", "regression", 2, "Linear slope",
     "Slope of the per-session fit, with trend", "Session date", "Slope"),
]


def _style_payload(trace, name: str) -> dict:
    payload = trace.to_plotly_json()
    payload.pop("xaxis", None)
    payload.pop("yaxis", None)
    payload["showlegend"] = False
    if payload.get("type") == "scatter":
        mode = payload.get("mode") or ""
        if "markers" in mode:
            marker = payload.setdefault("marker", {})
            big = name in ("training_outcomes", "valid_rate")
            size = marker.get("size", 5)
            marker["size"] = 7 if big else min(size if isinstance(size, (int, float)) else 5, 6)
            marker["line"] = {"color": "#ffffff", "width": 1}
        line = payload.get("line") or {}
        if str(payload.get("name", "")).endswith(" trend"):
            payload["line"] = {**line, "width": 2}
        elif mode == "lines" and name in ("training_outcomes", "valid_rate"):
            payload["line"] = {**line, "color": TREND, "width": 1.6}
        elif line.get("width", 0) > 0:
            line["width"] = min(line["width"], 2 if line.get("dash") == "dash" else 1.4)
            if line.get("color") in ("#111111", "#24364B", "#24364b"):
                line["color"] = TREND
    return payload


def _source_axis(source: go.Figure, direction: str, axis_index: int) -> dict:
    suffix = "" if axis_index == 1 else str(axis_index)
    axis = source.layout[direction + "axis" + suffix].to_plotly_json()
    for key in ("domain", "anchor", "matches", "overlaying", "position", "scaleanchor", "title"):
        axis.pop(key, None)
    if axis.get("tickmode") == "array" and len(axis.get("tickvals", [])) > 6:
        indexes = sorted({round(i * (len(axis["tickvals"]) - 1) / 5) for i in range(6)})
        axis["tickvals"] = [axis["tickvals"][i] for i in indexes]
        if "ticktext" in axis:
            axis["ticktext"] = [axis["ticktext"][i] for i in indexes]
    axis.pop("tickangle", None)
    return axis


def stage_legend(training_outcomes: go.Figure | None) -> list[dict]:
    seen: dict[str, str] = {}
    for trace in _axis_traces(training_outcomes, 1):
        if "markers" in (trace.mode or "") and trace.name and trace.name not in seen:
            color = trace.marker.color if trace.marker is not None else None
            if isinstance(color, str):
                seen[trace.name] = color
    labels = {"Training 1": "1st training", "Training 2": "2nd training"}
    return [{"name": labels.get(name, name), "color": color} for name, color in seen.items()]


def behavior_analysis_panels(plots: dict, frame: pd.DataFrame) -> list[dict]:
    """Seven small figures (one per card) instead of one large subplot grid."""
    plots = dict(plots)
    plots["combined_failures"] = combined_failure_figure(plots)
    plots["valid_rate"] = valid_rate_figure(plots.get("training_outcomes"), frame)
    panels = []
    for key, section, name, axis_index, title, subtitle, x_title, y_title in PANEL_CARDS:
        source = plots.get(name)
        traces = _axis_traces(source, axis_index)
        if not traces:
            continue
        figure = go.Figure()
        for trace in traces:
            figure.add_trace(_style_payload(trace, name))
        figure.update_xaxes(_source_axis(source, "x", axis_index))
        figure.update_yaxes(_source_axis(source, "y", axis_index))
        figure.update_xaxes(
            title={"text": x_title, "standoff": 8}, showgrid=False, showline=True, linecolor=LINE, linewidth=1,
            ticks="outside", ticklen=3, tickcolor=LINE, tickfont={"family": FONT, "size": 11, "color": INK_3},
            title_font={"family": FONT, "size": 11, "color": INK_3}, zeroline=False, automargin=True,
            showticklabels=True,
        )
        figure.update_yaxes(
            title={"text": y_title, "standoff": 6}, showgrid=True, gridcolor=GRID, gridwidth=1, showline=False,
            ticks="", tickfont={"family": FONT, "size": 11, "color": INK_3},
            title_font={"family": FONT, "size": 11, "color": INK_3}, nticks=6, zeroline=False, automargin=True,
        )
        if key == "failure_distribution":
            figure.add_annotation(
                xref="x domain", yref="y domain", x=1, y=1, xanchor="right", yanchor="top", showarrow=False,
                text='<span style="color:#246BCE">Earlier</span> → <span style="color:#D94A55">Latest</span>'
                     f'<br><span style="color:{INK}">┄ All sessions</span>',
                align="right", font={"family": FONT, "size": 11, "color": INK_2}, bgcolor="rgba(255,255,255,.85)", borderpad=2,
            )
        figure.update_layout(
            height=300, margin={"l": 8, "r": 12, "t": 8, "b": 8}, showlegend=False, hovermode="closest",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"family": FONT, "size": 11, "color": INK_2},
            hoverlabel={"bgcolor": "#ffffff", "bordercolor": LINE, "font": {"family": FONT, "size": 12, "color": INK}},
        )
        panels.append({"key": key, "section": section, "title": title, "subtitle": subtitle, "figure": figure})
    return panels
