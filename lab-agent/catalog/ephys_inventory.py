"""Read-only ephys inventory using the same mouse/date/probe layout as app2."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


def _date(folder: Path) -> str | None:
    try:
        return datetime.strptime(folder.name.replace("-", "_"), "%Y_%m_%d").date().isoformat()
    except ValueError:
        return None


def inventory(root: Path, limit: int = 100) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(f"Ephys directory is unavailable: {root}")
    rows: dict[tuple[str, str, str], dict] = {}
    for mouse_dir in root.iterdir():
        if not mouse_dir.is_dir():
            continue
        for session_dir in mouse_dir.iterdir():
            if not session_dir.is_dir() or (date := _date(session_dir)) is None:
                continue
            alf_dir = session_dir / "alf"
            if not alf_dir.is_dir():
                continue
            for probe_dir in alf_dir.iterdir():
                if not probe_dir.is_dir() or not probe_dir.name.casefold().startswith("probe"):
                    continue
                locations = probe_dir / "channel_locations.json"
                spikes = probe_dir / "spikes.times.npy"
                if not (locations.is_file() or spikes.is_file()):
                    continue
                key = mouse_dir.name, date, probe_dir.name.casefold()
                rows[key] = {
                    "mouse": key[0], "date": key[1], "probe": key[2],
                    "channel_locations": locations.is_file(), "spikes_times": spikes.is_file(),
                    "source": "IBL adjusted" if locations.is_file() else "ALF spikes only",
                }
        tracks = mouse_dir / "brainreg" / "segmentation" / "atlas_space" / "tracks"
        if tracks.is_dir():
            pattern = re.compile(rf"^{re.escape(mouse_dir.name)}_(\d{{4}}_\d{{2}}_\d{{2}})_(probe\d+)\.npy$", re.I)
            for path in tracks.glob("*.npy"):
                match = pattern.match(path.name)
                if match:
                    date = _date(Path(match.group(1)))
                    if date:
                        key = mouse_dir.name, date, match.group(2).casefold()
                        rows.setdefault(key, {"mouse": key[0], "date": key[1], "probe": key[2],
                                              "channel_locations": False, "spikes_times": False,
                                              "source": "Brainreg initial only"})
    ordered = sorted(rows.values(), key=lambda row: (row["mouse"], row["date"], row["probe"]))
    spike_rows = [row for row in ordered if row["spikes_times"]]
    return {
        "source": "ephys", "basis": "configured local coregistration directory",
        "unit": "unique mouse/date/probe",
        "recording_probe_count": len(spike_rows),
        "recording_session_count": len({(row["mouse"], row["date"]) for row in spike_rows}),
        "recording_mouse_count": len({row["mouse"] for row in spike_rows}),
        "channel_location_probe_count": sum(row["channel_locations"] for row in ordered),
        "brainreg_only_probe_count": sum(row["source"] == "Brainreg initial only" for row in ordered),
        "inventory_probe_count": len(ordered),
        "definition": "Recording requires spikes.times.npy under mouse/date/alf/probe; channel locations and Brainreg tracks alone do not establish a recording.",
        "rows": ordered[: max(1, min(limit, 200))],
        "rows_truncated": len(ordered) > max(1, min(limit, 200)),
    }
