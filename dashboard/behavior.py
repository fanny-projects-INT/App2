"""Behavior helpers shared by the API: recent session list and the combined failure curve."""

import pandas as pd
import plotly.graph_objects as go

from dashboard.plots.behavior import PROTOCOL_LABELS


def recent_sessions(frame, limit=24):
    """Keep distinct dated DB rows, most recent first, with numeric version ordering."""
    if frame.empty:
        return []
    local = frame.copy()
    local['_date'] = pd.to_datetime(local['Date'], errors='coerce', utc=True)
    local['_version'] = pd.to_numeric(local['Version'], errors='coerce')
    local = local.dropna(subset=['_date']).sort_values(
        ['_date','_version'], ascending=[False,False], kind='stable', na_position='last')
    sessions = []
    for row in (local if limit is None else local.head(limit)).to_dict('records'):
        protocol = pd.to_numeric(row.get('Protocol'), errors='coerce')
        protocol = int(protocol) if pd.notna(protocol) else None
        version = row.get('Version')
        if pd.isna(version):
            version = ''
        elif pd.notna(row['_version']) and float(row['_version']).is_integer():
            version = str(int(row['_version']))
        else:
            version = str(version)
        sessions.append(dict(
            date=row['_date'], version=version, protocol=protocol,
            label=PROTOCOL_LABELS.get(protocol, 'Other'), mouse=row.get('Mouse_ID'),
        ))
    return sessions


def combined_failure_figure(plots):
    """Overlay the existing global smooth curve on the per-session curves."""
    sessions = plots.get('kde_failures_by_session')
    distribution = plots.get('histogram_kde_failures')
    if sessions is None and distribution is None:
        return None
    figure = go.Figure(sessions) if sessions is not None else go.Figure()
    if sessions is None:
        figure.update_layout(distribution.layout)
    if distribution is not None:
        for trace in distribution.data:
            if trace.type != 'scatter':
                continue
            curve = go.Scatter(trace)
            curve.update(
                name='All sessions', mode='lines', fill=None,
                line={'color': '#111111', 'dash': 'dash', 'width': 2.2},
                hovertemplate='All sessions<br>%{x:.1f} consecutive failures<br>%{y:.3f} density<extra></extra>',
            )
            figure.add_trace(curve)
    figure.update_xaxes(range=[0, 30], autorange=False)
    return figure
