"""One bounded, read-only interface over the laboratory's configured sources."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import sqlglot
from pyarrow import feather, parquet
from sqlglot import exp

from catalog.ephys_inventory import inventory as ephys_inventory

from .alyx import AlyxConnector
from .data_sources import DataAccessError, DataSource, ReadOnlyDataSources

TABULAR_SUFFIXES = {".csv", ".tsv", ".feather", ".parquet", ".sqlite", ".db"}
OPERATIONS = {"count", "mean", "sum", "min", "max"}


class UnifiedDataAccess:
    def __init__(self, local: ReadOnlyDataSources, alyx: AlyxConnector, max_rows: int = 500):
        self.local = local
        self.alyx = alyx
        self.max_rows = max(1, min(max_rows, 1000))

    def sources(self) -> list[dict[str, Any]]:
        return [{"name": "alyx", "kind": "alyx", "read_only": True}, *[
            {"name": source.name, "kind": source.kind, "exists": source.path.exists(), "read_only": True}
            for source in self.local.sources.values()
        ]]

    def _resolve(self, source: str, resource: str = "") -> tuple[str, Path | None]:
        if source == "alyx":
            return "alyx", None
        item = self.local._source(source)
        if item.kind != "directory":
            if resource and item.kind != "sqlite":
                raise DataAccessError(f"Resource is not applicable to {source}")
            return item.kind, item.path
        if not resource:
            return "directory", item.path
        root = item.path.resolve()
        file_resource = resource.split("::", 1)[0]
        candidate = (root / file_resource).resolve()
        if candidate == root or root not in candidate.parents or not candidate.is_file():
            raise DataAccessError("Resource must be a file within the configured directory")
        if candidate.suffix.lower() not in TABULAR_SUFFIXES:
            raise DataAccessError("This file is not a supported tabular resource")
        suffix = candidate.suffix.lower()
        return ({".db": "sqlite", ".sqlite": "sqlite"}.get(suffix, suffix.lstrip("."))), candidate

    def describe(self, source: str, resource: str = "") -> dict[str, Any]:
        kind, path = self._resolve(source, resource)
        if kind == "alyx":
            schema = self.alyx.describe_schema()
            if resource:
                if resource not in schema["endpoints"]:
                    raise DataAccessError(f"Unknown Alyx endpoint: {resource}")
                return {"source": source, "resource": resource, "kind": kind,
                        "endpoint_available": True, "fields": "Use query_data with a small limit to inspect records"}
            return {"source": source, "kind": kind, **schema}
        if path is None or not path.exists():
            raise DataAccessError(f"Source is unavailable: {source}")
        if kind == "directory":
            result = {"source": source, "kind": kind,
                      "resources": self.local.list_files(source, "*", min(self.max_rows, 100)),
                      "supported_tabular_extensions": sorted(TABULAR_SUFFIXES)}
            if source == "ephys":
                result["recording_inventory"] = ephys_inventory(path, limit=100)
            return result
        if kind == "sqlite":
            with closing(sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)) as db:
                tables = []
                for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"):
                    escaped = name.replace('"', '""')
                    columns = [{"name": row[1], "type": row[2]} for row in db.execute(f'PRAGMA table_info("{escaped}")')]
                    tables.append({"name": name, "columns": columns})
            return {"source": source, "resource": resource, "kind": kind, "tables": tables}
        if kind == "feather":
            with pa.memory_map(str(path), "r") as mapped:
                schema = pa.ipc.open_file(mapped).schema
            columns = [{"name": field.name, "type": str(field.type)} for field in schema]
        elif kind == "parquet":
            columns = [{"name": field.name, "type": str(field.type)} for field in parquet.read_schema(path)]
        else:
            separator = "\t" if kind == "tsv" else ","
            columns = [{"name": str(name), "type": str(dtype)} for name, dtype in pd.read_csv(path, sep=separator, nrows=10).dtypes.items()]
        return {"source": source, "resource": resource, "kind": kind, "columns": columns}

    def query(self, source: str, resource: str = "", filters: dict[str, Any] | None = None,
              columns: list[str] | None = None, limit: int = 100) -> dict[str, Any]:
        limit = max(1, min(int(limit), self.max_rows))
        filters = filters or {}
        if not isinstance(filters, dict) or not all(isinstance(k, str) for k in filters):
            raise DataAccessError("Filters must be a mapping of field names to exact values")
        kind, path = self._resolve(source, resource)
        if kind == "alyx":
            if not resource:
                raise DataAccessError("Select an Alyx endpoint")
            rows = self.alyx.query(resource, filters, limit + 1)
            if columns:
                rows = [{key: row.get(key) for key in columns} for row in rows]
            return {"source": source, "resource": resource, "rows": rows[:limit],
                    "returned_rows": min(len(rows), limit), "truncated": len(rows) > limit}
        if kind == "directory":
            raise DataAccessError("Select a tabular file from describe_source")
        if path is None or not path.is_file():
            raise DataAccessError("Source file is unavailable")
        if kind == "sqlite":
            if not resource or (self.local.sources.get(source, DataSource(source, path, kind)).kind == "directory" and "::" not in resource):
                raise DataAccessError("Select a SQLite table (for directory files use path::table)")
            table = resource.rsplit("::", 1)[-1]
            schema_resource = resource.split("::", 1)[0] if "::" in resource else ""
            tables = self.describe(source, schema_resource)["tables"]
            if not table or table not in {item["name"] for item in tables}:
                raise DataAccessError("Unknown SQLite table")
            escaped = lambda value: '"' + value.replace('"', '""') + '"'
            available = {col["name"] for item in tables if item["name"] == table for col in item["columns"]}
            if any(key not in available for key in filters) or (columns and any(key not in available for key in columns)):
                raise DataAccessError("Unknown SQLite column")
            selection = ", ".join(map(escaped, columns)) if columns else "*"
            where = " AND ".join(f"{escaped(key)} = ?" for key in filters)
            sql = f"SELECT {selection} FROM {escaped(table)}" + (f" WHERE {where}" if where else "") + " LIMIT ?"
            with closing(sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                rows = [dict(row) for row in db.execute(sql, (*filters.values(), limit + 1))]
            return {"source": source, "resource": resource, "rows": rows[:limit],
                    "returned_rows": min(len(rows), limit), "truncated": len(rows) > limit}
        if kind == "feather":
            frame = pd.read_feather(path, columns=list(dict.fromkeys([*(columns or []), *filters])) or None)
        elif kind == "parquet":
            frame = pd.read_parquet(path, columns=list(dict.fromkeys([*(columns or []), *filters])) or None)
        else:
            frame = pd.read_csv(path, sep="\t" if kind == "tsv" else ",", usecols=list(dict.fromkeys([*(columns or []), *filters])) or None)
        for key, value in filters.items():
            if key not in frame:
                raise DataAccessError(f"Unknown column: {key}")
            frame = frame[frame[key] == value]
        if columns:
            frame = frame[columns]
        return {"source": source, "resource": resource, "rows": frame.head(limit).to_dict("records"),
                "returned_rows": min(len(frame), limit), "truncated": len(frame) > limit}

    def query_sql(self, source: str, sql: str, resource: str = "", limit: int = 500) -> dict[str, Any]:
        """Run one read-only SQL query against the complete configured local source."""
        limit = max(1, min(int(limit), self.max_rows))
        if any(character in resource for character in "*?["):
            return self._query_directory_glob(source, resource, sql, limit)
        kind, path = self._resolve(source, resource)
        if kind == "alyx":
            raise DataAccessError("SQL is only available for configured local data sources")
        if path is None or not path.is_file():
            raise DataAccessError(f"Source is unavailable: {source}")
        if kind == "sqlite":
            return self._query_sqlite(path, sql, source, resource, limit)
        if kind in {"feather", "parquet", "csv", "tsv"}:
            return self._query_tabular(path, kind, sql, source, resource, limit)
        raise DataAccessError(f"SQL analysis is not supported for {kind} resources")

    def _query_directory_glob(
        self, source: str, pattern: str, sql: str, limit: int
    ) -> dict[str, Any]:
        directory = self.local._source(source, "directory").path.resolve()
        if Path(pattern).is_absolute() or any(
            part == ".." for part in pattern.replace("\\", "/").split("/")
        ):
            raise DataAccessError("Resource pattern must stay inside the configured directory")
        files = sorted(
            path.resolve()
            for path in directory.glob(pattern)
            if path.is_file()
            and path.resolve().parent != directory.parent
            and directory in path.resolve().parents
            and path.suffix.lower() in {".feather", ".parquet", ".csv", ".tsv"}
        )
        if not files:
            raise DataAccessError(f"No supported tabular files match resource pattern: {pattern}")
        if len(files) > 1000:
            raise DataAccessError(
                f"Resource pattern matched {len(files)} files; narrow it to at most 1000 files"
            )
        total_bytes = sum(path.stat().st_size for path in files)
        if total_bytes > 512 * 1024 * 1024:
            raise DataAccessError(
                "Matched files exceed the 512 MiB in-memory analysis limit; narrow the resource pattern"
            )
        kinds = {path.suffix.lower() for path in files}
        if len(kinds) != 1:
            raise DataAccessError("A resource pattern must match one tabular file format")
        kind = {".feather": "feather", ".parquet": "parquet", ".csv": "csv", ".tsv": "tsv"}[
            next(iter(kinds))
        ]
        return self._query_tabular_files(files, kind, sql, source, pattern, limit, directory)

    @staticmethod
    def _query_sqlite(path: Path, sql: str, source: str, resource: str, limit: int) -> dict[str, Any]:
        uri = f"file:{path.as_posix()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only = ON")
            allowed_actions = {
                sqlite3.SQLITE_SELECT,
                sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION,
                getattr(sqlite3, "SQLITE_RECURSIVE", -1),
            }
            db.set_authorizer(
                lambda action, _arg1, _arg2, _database, _trigger:
                sqlite3.SQLITE_OK if action in allowed_actions else sqlite3.SQLITE_DENY
            )
            cursor = db.execute(sql)
            rows = [dict(row) for row in cursor.fetchmany(limit + 1)]
        return {
            "source": source,
            "resource": resource or None,
            "rows": rows[:limit],
            "returned_rows": min(len(rows), limit),
            "truncated": len(rows) > limit,
            "coverage": "query ran against the complete local database; output is row-limited",
        }

    @staticmethod
    def _query_tabular(
        path: Path, kind: str, sql: str, source: str, resource: str, limit: int
    ) -> dict[str, Any]:
        return UnifiedDataAccess._query_tabular_files(
            [path], kind, sql, source, resource, limit
        )

    @staticmethod
    def _query_tabular_files(
        paths: list[Path], kind: str, sql: str, source: str, resource: str, limit: int,
        root: Path | None = None,
    ) -> dict[str, Any]:
        statements = sqlglot.parse(sql, read="duckdb")
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            raise DataAccessError("Only one read-only SELECT query is allowed")
        query = statements[0]
        if any(
            isinstance(item, exp.Star)
            or isinstance(item, exp.Column) and item.is_star
            for select in query.find_all(exp.Select)
            for item in select.expressions
        ):
            raise DataAccessError(
                "SELECT * is disabled for tabular files; name the columns to keep the read bounded"
            )

        tables = []
        for path in paths:
            field_names = UnifiedDataAccess._tabular_columns(path, kind)
            available = {name.casefold(): name for name in field_names}
            requested = {
                available[column.name.casefold()]
                for column in query.find_all(exp.Column)
                if not column.is_star and column.name.casefold() in available
            }
            if not requested:
                if not field_names:
                    raise DataAccessError(f"Tabular source has no columns to query: {path}")
                requested.add(field_names[0])
            table = UnifiedDataAccess._read_tabular(path, kind, requested)
            if root is not None:
                relative_path = path.relative_to(root).as_posix()
                table = table.append_column(
                    "source_file", pa.array([relative_path] * table.num_rows)
                )
            tables.append(table)
        try:
            table = pa.concat_tables(tables, promote_options="permissive")
        except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
            raise DataAccessError(
                f"Matched files do not have compatible column types: {exc}"
            ) from exc
        with duckdb.connect(
            ":memory:",
            config={
                "enable_external_access": "false",
                "autoinstall_known_extensions": "false",
                "autoload_known_extensions": "false",
            },
        ) as db:
            db.register("data", table)
            parsed_statements = db.extract_statements(sql)
            if len(parsed_statements) != 1 or parsed_statements[0].type != duckdb.StatementType.SELECT:
                raise DataAccessError("Only one read-only SELECT query is allowed")
            cursor = db.execute(sql)
            columns = [item[0] for item in cursor.description]
            rows = [dict(zip(columns, row)) for row in cursor.fetchmany(limit + 1)]
        return {
            "source": source,
            "resource": resource or None,
            "table": "data",
            "rows": rows[:limit],
            "returned_rows": min(len(rows), limit),
            "truncated": len(rows) > limit,
            "coverage": f"query ran against the complete {kind} resource; output is row-limited",
        }

    @staticmethod
    def _tabular_columns(path: Path, kind: str) -> list[str]:
        if kind == "feather":
            with pa.memory_map(str(path), "r") as mapped:
                return pa.ipc.open_file(mapped).schema.names
        if kind == "parquet":
            return parquet.read_schema(path).names
        return list(pd.read_csv(path, sep="\t" if kind == "tsv" else ",", nrows=0).columns)

    @staticmethod
    def _read_tabular(path: Path, kind: str, columns: set[str]) -> pa.Table:
        selected = sorted(columns)
        if kind == "feather":
            return feather.read_table(path, columns=selected, memory_map=True)
        if kind == "parquet":
            return parquet.read_table(path, columns=selected, memory_map=True)
        frame = pd.read_csv(
            path, sep="\t" if kind == "tsv" else ",", usecols=selected
        )
        return pa.Table.from_pandas(frame, preserve_index=False)

    def aggregate(self, source: str, resource: str, field: str, operation: str = "mean",
                  filters: dict[str, Any] | None = None, group_by: str = "") -> dict[str, Any]:
        """Exact for local tabular data; Alyx reports sample coverage explicitly."""
        if operation not in OPERATIONS:
            raise DataAccessError(f"Unsupported operation: {operation}")
        filters = filters or {}
        kind, path = self._resolve(source, resource)
        needed = list(dict.fromkeys([field, *([group_by] if group_by else []), *filters]))
        if kind == "alyx":
            records = self.alyx.query(resource, filters, self.max_rows)
            coverage = "up to configured limit; result may be incomplete"
            frame = pd.DataFrame(records)
        elif kind == "sqlite":
            schema_resource = resource.split("::", 1)[0] if "::" in resource else ""
            table = resource.rsplit("::", 1)[-1]
            schema = self.describe(source, schema_resource)
            match = next((item for item in schema["tables"] if item["name"] == table), None)
            if match is None:
                raise DataAccessError("Unknown SQLite table")
            available = {item["name"] for item in match["columns"]}
            if any(name not in available for name in needed):
                raise DataAccessError("Unknown SQLite column")
            escaped = lambda value: '"' + value.replace('"', '""') + '"'
            where = " AND ".join(f"{escaped(key)} = ?" for key in filters)
            sql = f"SELECT {', '.join(map(escaped, needed))} FROM {escaped(table)}" + (f" WHERE {where}" if where else "")
            with closing(sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)) as db:
                frame = pd.read_sql_query(sql, db, params=tuple(filters.values()))
            coverage = "all matching rows"
        elif kind in {"feather", "parquet", "csv", "tsv"}:
            if kind == "feather":
                frame = pd.read_feather(path, columns=needed)
            elif kind == "parquet":
                frame = pd.read_parquet(path, columns=needed)
            else:
                frame = pd.read_csv(path, sep="\t" if kind == "tsv" else ",", usecols=needed)
            for key, value in filters.items():
                frame = frame[frame[key] == value]
            coverage = "all matching rows"
        else:
            raise DataAccessError("Select a supported tabular resource")
        if field not in frame or (group_by and group_by not in frame):
            raise DataAccessError("Unknown field or group_by column")
        series = pd.to_numeric(frame[field], errors="coerce") if operation in {"mean", "sum"} else frame[field]
        frame = frame.assign(_value=series)
        if group_by:
            grouped = frame.groupby(group_by, dropna=False)["_value"]
            values = grouped.agg(operation).head(self.max_rows)
            results = [{"group": str(key), "value": None if pd.isna(value) else value} for key, value in values.items()]
        else:
            value = getattr(frame["_value"], operation)()
            results = [{"value": None if pd.isna(value) else value}]
        return {"source": source, "resource": resource, "field": field, "operation": operation,
                "group_by": group_by or None, "matching_rows": len(frame), "coverage": coverage,
                "results": results}
