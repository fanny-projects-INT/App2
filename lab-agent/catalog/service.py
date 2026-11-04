from __future__ import annotations

import sqlite3
from pathlib import Path
from .models import ExperimentRecord, SourceSchema
from connectors.data_sources import DataSource
import pandas as pd


class DataCatalog:
    """Small read-only schema catalog for configured local data sources."""

    def __init__(self, sources: tuple[DataSource, ...] = ()):
        self.sources = tuple(sources)

    def inspect(self) -> list[SourceSchema]:
        result = []
        for source in self.sources:
            path = Path(source.path)
            if not path.exists():
                result.append(SourceSchema(source.name, source.kind, str(path), False))
                continue
            if source.kind == "sqlite":
                result.append(self._sqlite(source.name, path))
            elif source.kind == "feather":
                frame = pd.read_feather(path)
                result.append(SourceSchema(source.name, source.kind, str(path), True, tuple(
                    {"name": str(col), "dtype": str(frame[col].dtype)} for col in frame.columns
                )))
            elif source.kind == "directory":
                extensions = sorted({p.suffix.lower() for p in path.rglob("*") if p.is_file() and p.suffix})
                result.append(SourceSchema(source.name, source.kind, str(path), True, file_extensions=tuple(extensions)))
        return result

    @staticmethod
    def _sqlite(name: str, path: Path) -> SourceSchema:
        uri = f"file:{path.as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            tables = []
            for table, kind in db.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') ORDER BY name"):
                columns = [{"name": row[1], "type": row[2] or ""} for row in db.execute(f'PRAGMA table_info("{table}")')]
                tables.append({"name": table, "kind": kind, "columns": columns})
        return SourceSchema(name, "sqlite", str(path), True, tables=tuple(tables))

    def list_experiments(self) -> list[ExperimentRecord]:
        return []

