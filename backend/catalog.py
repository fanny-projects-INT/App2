"""Read-only metadata catalog shared by the first React screens.

Only the four lightweight Behavior columns already used by Streamlit navigation
are loaded. Scientific arrays and complete DataFrames never cross the API.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re

import pandas as pd

from backend.config import Settings
from backend.data_cache import mirror_path
from backend.models import HomeTotals, MouseSummary, MiceResponse, TimelineEvent
from dashboard.plots.behavior import PROTOCOL_LABELS


EXCLUDED_MOUSE_IDS = {"000", "001", "VF000", "VF001"}
BEHAVIOR_COLUMNS = ["Mouse_ID", "Date", "Version", "Protocol"]


def is_visible_mouse(mouse: object) -> bool:
    return str(mouse).strip().upper() not in EXCLUDED_MOUSE_IDS


def _date(value: object) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else pd.Timestamp(parsed)


def _iso_date(value: pd.Timestamp | None) -> str | None:
    return value.strftime("%Y-%m-%d") if value is not None else None


@dataclass
class _MutableSummary:
    latest: pd.Timestamp | None = None
    latest_behavior: pd.Timestamp | None = None
    behavior_sessions: int = 0
    task_sessions: int = 0
    ephys_dates: set[str] | None = None
    ephys_probes: dict[str, set[str]] | None = None
    openfield_sessions: int = 0
    protocols: Counter | None = None

    def __post_init__(self) -> None:
        self.ephys_dates = set()
        self.ephys_probes = defaultdict(set)
        self.protocols = Counter()

    def see_date(self, value: object) -> None:
        candidate = _date(value)
        if candidate is not None and (self.latest is None or candidate > self.latest):
            self.latest = candidate


class CatalogService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def list_mice(self) -> MiceResponse:
        summaries: defaultdict[str, _MutableSummary] = defaultdict(_MutableSummary)
        timeline: list[TimelineEvent] = []
        self._add_behavior(summaries, timeline)
        self._add_ephys(summaries, timeline)
        self._add_openfield(summaries, timeline)

        items = [self._freeze(mouse, summary) for mouse, summary in summaries.items()]
        items.sort(key=lambda item: (item.latest_session or "", item.mouse), reverse=True)
        totals = HomeTotals(
            mice=len(items),
            behavior_sessions=sum(item.behavior_sessions for item in items),
            task_sessions=sum(item.task_sessions for item in items),
            ephys_sessions=sum(item.ephys_sessions for item in items),
            single_insertions=sum(
                len(probes) == 1
                for summary in summaries.values()
                for probes in summary.ephys_probes.values()
            ),
            double_insertions=sum(
                len(probes) >= 2
                for summary in summaries.values()
                for probes in summary.ephys_probes.values()
            ),
            openfield_sessions=sum(item.openfield_sessions for item in items),
        )
        timeline.sort(key=lambda event: (event.date, event.mouse, event.kind))
        return MiceResponse(
            items=items,
            totals=totals,
            timeline=timeline,
            local_db_updated=self._local_db_updated(),
        )

    def _local_db_updated(self) -> str | None:
        """Return the local behavior database file's last-modified day."""
        try:
            return datetime.fromtimestamp(self.settings.behavior_db.stat().st_mtime).date().isoformat()
        except (OSError, ValueError, OverflowError):
            return None

    def mouse_summary(self, mouse: str) -> MouseSummary | None:
        wanted = mouse.strip().casefold()
        return next(
            (item for item in self.list_mice().items if item.mouse.casefold() == wanted),
            None,
        )

    def _add_behavior(
        self,
        summaries: defaultdict[str, _MutableSummary],
        timeline: list[TimelineEvent],
    ) -> None:
        path = mirror_path(self.settings.behavior_db)
        if not path.is_file():
            return
        frame = pd.read_feather(path, columns=BEHAVIOR_COLUMNS)
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        for row in frame.itertuples(index=False):
            mouse = str(row.Mouse_ID).strip()
            if not mouse or not is_visible_mouse(mouse):
                continue
            summary = summaries[mouse]
            summary.behavior_sessions += 1
            summary.see_date(row.Date)
            behavior_date = _date(row.Date)
            if behavior_date is not None and (summary.latest_behavior is None or behavior_date > summary.latest_behavior):
                summary.latest_behavior = behavior_date
            protocol = pd.to_numeric(row.Protocol, errors="coerce")
            if pd.notna(protocol):
                protocol_id = int(protocol)
                summary.protocols[str(protocol_id)] += 1
                if protocol_id == 3:
                    summary.task_sessions += 1
            else:
                protocol_id = None
            session_date = _iso_date(_date(row.Date))
            if session_date:
                label = PROTOCOL_LABELS.get(protocol_id, "VFT")
                timeline.append(TimelineEvent(
                    date=session_date, mouse=mouse, kind="VFT", label=label,
                ))

    def _add_ephys(
        self,
        summaries: defaultdict[str, _MutableSummary],
        timeline: list[TimelineEvent],
    ) -> None:
        root = self.settings.ephys_root
        if not root.is_dir():
            return
        for mouse_dir in (item for item in root.iterdir() if item.is_dir()):
            if not is_visible_mouse(mouse_dir.name):
                continue
            for session_dir in (item for item in mouse_dir.iterdir() if item.is_dir()):
                session_date = _date(session_dir.name.replace("_", "-"))
                probes = self._ephys_probes(session_dir)
                if session_date is None or not probes:
                    continue
                label = session_date.strftime("%Y-%m-%d")
                summaries[mouse_dir.name].ephys_dates.add(label)
                summaries[mouse_dir.name].ephys_probes[label].update(probes)
                summaries[mouse_dir.name].see_date(session_date)

            tracks = self._casefold_child(mouse_dir, "brainreg")
            for part in ("segmentation", "atlas_space", "tracks"):
                tracks = self._casefold_child(tracks, part)
            if tracks.is_dir():
                pattern = re.compile(
                    rf"^{re.escape(mouse_dir.name)}_(?P<date>\d{{4}}_\d{{2}}_\d{{2}})_(?P<probe>probe\d+)$",
                    re.IGNORECASE,
                )
                for path in tracks.glob("*.npy"):
                    match = pattern.match(path.stem)
                    if match:
                        value = match.group("date").replace("_", "-")
                        summaries[mouse_dir.name].ephys_dates.add(value)
                        summaries[mouse_dir.name].ephys_probes[value].add(match.group("probe").casefold())
                        summaries[mouse_dir.name].see_date(value)

            for value in sorted(summaries[mouse_dir.name].ephys_dates):
                timeline.append(TimelineEvent(
                    date=value, mouse=mouse_dir.name, kind="Ephys", label="Ephys",
                ))

    @staticmethod
    def _ephys_probes(session_dir: Path) -> set[str]:
        alf_dirs = [item for item in session_dir.iterdir() if item.is_dir() and item.name.casefold() == "alf"]
        if not alf_dirs:
            return set()
        return {
            child.name.casefold()
            for child in alf_dirs[0].iterdir()
            if (
            child.is_dir()
            and child.name.casefold().startswith("probe")
            and any(file.name.casefold() == "channel_locations.json" for file in child.iterdir())
            )
        }

    @staticmethod
    def _casefold_child(parent: Path, name: str) -> Path:
        if not parent.is_dir():
            return parent / name
        return next(
            (child for child in parent.iterdir() if child.name.casefold() == name.casefold()),
            parent / name,
        )

    def _add_openfield(
        self,
        summaries: defaultdict[str, _MutableSummary],
        timeline: list[TimelineEvent],
    ) -> None:
        root = self.settings.openfield_root
        if not root.is_dir():
            return
        for mouse_dir in (item for item in root.iterdir() if item.is_dir()):
            if not is_visible_mouse(mouse_dir.name):
                continue
            for assay_dir in (
                item for item in mouse_dir.iterdir()
                if item.is_dir() and item.name.upper() in {"OFT", "LDT", "SIT"}
            ):
                for session_dir in (item for item in assay_dir.iterdir() if item.is_dir()):
                    session_date = _date(session_dir.name.replace("_", "-"))
                    if session_date is None:
                        continue
                    if assay_dir.name.upper() == "SIT":
                        stems = [
                            path.stem.casefold() for path in session_dir.rglob("*")
                            if path.is_file() and path.suffix.casefold() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
                        ]
                        if not any("alone" in stem for stem in stems) or not any("visitor" in stem for stem in stems):
                            continue
                    summaries[mouse_dir.name].openfield_sessions += 1
                    summaries[mouse_dir.name].see_date(session_date)
                    timeline.append(TimelineEvent(
                        date=session_date.strftime("%Y-%m-%d"),
                        mouse=mouse_dir.name,
                        kind="Arena",
                        label=assay_dir.name.upper(),
                    ))

        incoming = root / "incomming" / "SIT"
        if incoming.is_dir():
            pattern = re.compile(r"^(VF\d+)_(\d{4}_\d{2}_\d{2})_SIT(?:_|\b)", re.IGNORECASE)
            grouped: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
            for path in (item for item in incoming.iterdir() if item.is_file()):
                match = pattern.match(path.stem)
                if match:
                    grouped[(match.group(1).upper(), match.group(2))].add(path.stem.casefold())
            for (mouse, raw_date), stems in grouped.items():
                if not is_visible_mouse(mouse) or not any("alone" in stem for stem in stems) or not any("visitor" in stem for stem in stems):
                    continue
                summaries[mouse].openfield_sessions += 1
                summaries[mouse].see_date(raw_date.replace("_", "-"))
                timeline.append(TimelineEvent(
                    date=raw_date.replace("_", "-"), mouse=mouse, kind="Arena", label="SIT",
                ))

    @staticmethod
    def _freeze(mouse: str, summary: _MutableSummary) -> MouseSummary:
        protocol_counts = {
            PROTOCOL_LABELS.get(int(protocol), f"Protocol {protocol}"): count
            for protocol, count in sorted(summary.protocols.items())
        }
        return MouseSummary(
            mouse=mouse,
            latest_session=_iso_date(summary.latest),
            latest_behavior_session=_iso_date(summary.latest_behavior),
            behavior_sessions=summary.behavior_sessions,
            task_sessions=summary.task_sessions,
            ephys_sessions=len(summary.ephys_dates),
            openfield_sessions=summary.openfield_sessions,
            protocol_counts=protocol_counts,
            category_counts={
                "1st training": int(summary.protocols.get("1", 0)),
                "2nd training": int(summary.protocols.get("2", 0)),
                "Task": int(summary.protocols.get("3", 0)),
                "Flexiflipping": int(summary.protocols.get("4", 0)),
                "Arena": summary.openfield_sessions,
            },
        )
