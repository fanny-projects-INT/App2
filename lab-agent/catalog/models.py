from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class DatasetRecord:
    uri: str
    kind: str
    read_only: bool = True
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentRecord:
    experiment_id: str
    subject: str | None = None
    session_start: datetime | None = None
    datasets: tuple[DatasetRecord, ...] = ()


@dataclass(frozen=True)
class SourceSchema:
    name: str
    kind: str
    path: str
    exists: bool
    columns: tuple[dict[str, str], ...] = ()
    tables: tuple[dict[str, object], ...] = ()
    file_extensions: tuple[str, ...] = ()

