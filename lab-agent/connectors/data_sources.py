from __future__ import annotations

import fnmatch
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


class DataAccessError(ValueError):
    """Raised when a read-only data request is outside the configured allow-list."""


@dataclass(frozen=True)
class DataSource:
    name: str
    path: Path
    kind: str


class ReadOnlyDataSources:
    """Read-only access to the databases and inventories used by the dashboard."""

    def __init__(self, sources: tuple[DataSource, ...], max_rows: int = 500):
        self.sources = {source.name: source for source in sources}
        self.max_rows = max(1, min(max_rows, 10_000))

    def describe(self) -> list[dict[str, str]]:
        return [
            {"name": source.name, "kind": source.kind, "path": str(source.path), "exists": str(source.path.exists())}
            for source in self.sources.values()
        ]

    def _source(self, name: str, expected_kind: str | None = None) -> DataSource:
        try:
            source = self.sources[name]
        except KeyError as exc:
            raise DataAccessError(f"Unknown data source: {name}") from exc
        if expected_kind and source.kind != expected_kind:
            raise DataAccessError(f"Source {name!r} is not a {expected_kind} source")
        return source

    def query_sqlite(self, source_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        source = self._source(source_name, "sqlite")
        statement = sql.strip().lstrip("(").strip()
        if not re.match(r"^(select|with|pragma)\b", statement, flags=re.I):
            raise DataAccessError("Only SELECT, WITH and PRAGMA statements are allowed")
        if ";" in statement.rstrip(";"):
            raise DataAccessError("Multiple SQL statements are not allowed")
        if not source.path.is_file():
            raise DataAccessError(f"SQLite source does not exist: {source.path}")
        uri = f"file:{source.path.as_posix()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            connection.row_factory = sqlite3.Row
            cursor = connection.execute(statement, params)
            return [dict(row) for row in cursor.fetchmany(self.max_rows)]
        finally:
            connection.close()

    def query_feather(
        self, source_name: str, columns: list[str] | None = None, equals: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        source = self._source(source_name, "feather")
        if not source.path.is_file():
            raise DataAccessError(f"Feather source does not exist: {source.path}")
        frame = pd.read_feather(source.path, columns=columns)
        for column, value in (equals or {}).items():
            if column not in frame.columns:
                raise DataAccessError(f"Unknown Feather column: {column}")
            frame = frame[frame[column] == value]
        sample = frame.head(self.max_rows)
        return {"columns": list(frame.columns), "rows": sample.to_dict(orient="records"), "total_rows": int(len(frame))}

    def list_files(self, source_name: str, pattern: str = "*", limit: int = 200) -> list[str]:
        source = self._source(source_name, "directory")
        if not source.path.is_dir():
            raise DataAccessError(f"Directory source does not exist: {source.path}")
        limit = max(1, min(limit, self.max_rows))
        found = []
        for path in source.path.rglob("*"):
            if path.is_file() and fnmatch.fnmatch(path.name, pattern):
                found.append(str(path.relative_to(source.path)))
                if len(found) >= limit:
                    break
        return found

