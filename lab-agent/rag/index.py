from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from connectors.local_repos import LocalRepositoryConnector


_STOP_WORDS = {
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en",
    "est", "et", "il", "la", "le", "les", "ou", "où", "par", "pas", "pour", "que",
    "qui", "sur", "un", "une", "the", "is", "in", "of", "to", "where", "with",
}


@dataclass(frozen=True)
class SearchResult:
    repository: str
    path: str
    snippet: str
    score: float

    @property
    def citation(self) -> str:
        return f"{self.repository}:{self.path}"


@dataclass(frozen=True)
class IndexReport:
    repository: str
    scanned: int
    updated: int
    removed: int


class LocalCodeIndex:
    """Small local FTS5 index. File contents never leave the machine during indexing."""

    def __init__(self, database_path: Path):
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path = database_path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA secure_delete = ON")
        return connection

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._database() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY,
                    repository TEXT NOT NULL,
                    path TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    content TEXT NOT NULL,
                    UNIQUE(repository, path)
                )"""
            )
            db.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                    repository, path, content, content='documents', content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                )"""
            )

    @staticmethod
    def _digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def index_repository(self, connector: LocalRepositoryConnector, repository: str) -> IndexReport:
        repo = connector.repository(repository)
        files = list(connector.iter_files(repository))
        seen: set[str] = set()
        updated = 0
        with self._database() as db:
            existing = {
                row["path"]: row
                for row in db.execute(
                    "SELECT id, path, mtime_ns, size FROM documents WHERE repository = ?",
                    (repository,),
                )
            }
            for path in files:
                relative = path.relative_to(repo.path).as_posix()
                seen.add(relative)
                stat = path.stat()
                old = existing.get(relative)
                if old and old["mtime_ns"] == stat.st_mtime_ns and old["size"] == stat.st_size:
                    continue
                content = path.read_text(encoding="utf-8", errors="replace")
                digest = self._digest(content)
                if old:
                    db.execute("DELETE FROM documents_fts WHERE rowid = ?", (old["id"],))
                    db.execute(
                        "UPDATE documents SET mtime_ns=?, size=?, sha256=?, content=? WHERE id=?",
                        (stat.st_mtime_ns, stat.st_size, digest, content, old["id"]),
                    )
                    row_id = old["id"]
                else:
                    cursor = db.execute(
                        "INSERT INTO documents(repository,path,mtime_ns,size,sha256,content) VALUES(?,?,?,?,?,?)",
                        (repository, relative, stat.st_mtime_ns, stat.st_size, digest, content),
                    )
                    row_id = cursor.lastrowid
                db.execute(
                    "INSERT INTO documents_fts(rowid,repository,path,content) VALUES(?,?,?,?)",
                    (row_id, repository, relative, content),
                )
                updated += 1

            stale = [(row["id"], path) for path, row in existing.items() if path not in seen]
            for row_id, _ in stale:
                db.execute("DELETE FROM documents_fts WHERE rowid = ?", (row_id,))
                db.execute("DELETE FROM documents WHERE id = ?", (row_id,))
        return IndexReport(repository, len(files), updated, len(stale))

    def index_all(self, connector: LocalRepositoryConnector) -> list[IndexReport]:
        return [self.index_repository(connector, name) for name in connector.repository_names]

    @staticmethod
    def _fts_query(query: str) -> str:
        tokens = [
            token for token in re.findall(r"[\w.-]+", query.lower(), flags=re.UNICODE)
            if len(token) > 1 and token not in _STOP_WORDS
        ]
        # Natural-language questions contain words that may not occur verbatim in source code.
        # OR keeps recall useful; BM25 still ranks files matching several terms first.
        return " OR ".join(f'"{token.replace(chr(34), "")}"' for token in tokens[:12])

    def search(self, query: str, limit: int = 8, repository: str | None = None) -> list[SearchResult]:
        fts_query = self._fts_query(query)
        if not fts_query:
            return []
        sql = """SELECT d.repository, d.path,
                    snippet(documents_fts, 2, '[', ']', ' … ', 24) AS snippet,
                    bm25(documents_fts) AS rank
                 FROM documents_fts
                 JOIN documents d ON d.id = documents_fts.rowid
                 WHERE documents_fts MATCH ?"""
        params: list[object] = [fts_query]
        if repository:
            sql += " AND d.repository = ?"
            params.append(repository)
        sql += " ORDER BY rank LIMIT ?"
        params.append(max(1, min(limit, 50)))
        with self._database() as db:
            rows = db.execute(sql, params).fetchall()
        return [
            SearchResult(row["repository"], row["path"], row["snippet"], float(row["rank"]))
            for row in rows
        ]

    def document_count(self) -> int:
        with self._database() as db:
            return int(db.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def compact(self) -> None:
        """Rewrite the local database so deleted document content cannot remain in free pages."""
        with self._database() as db:
            db.execute("VACUUM")

