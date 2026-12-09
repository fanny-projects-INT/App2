from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path
from typing import Iterator

from config.settings import RepositorySettings


# These patterns are always denied, even if a repository configuration omits them.
_SENSITIVE_PATTERNS = (
    ".env", ".env.*", ".aws", ".ssh", ".secrets", ".streamlit", "secrets.*", "credentials*",
    "*.pem", "*.key", "id_rsa", "id_ed25519",
)


class RepositoryAccessError(ValueError):
    pass


class LocalRepositoryConnector:
    """Read-only, allow-listed access to configured local repositories."""

    def __init__(self, repositories: tuple[RepositorySettings, ...], max_file_bytes: int):
        self._repos = {repo.name: repo for repo in repositories}
        self.max_file_bytes = max_file_bytes

    @property
    def repository_names(self) -> tuple[str, ...]:
        return tuple(self._repos)

    def repository(self, name: str) -> RepositorySettings:
        try:
            return self._repos[name]
        except KeyError as exc:
            raise RepositoryAccessError(f"Repository non autorisé: {name}") from exc

    def _safe_path(self, name: str, relative_path: str) -> Path:
        repo = self.repository(name)
        candidate = (repo.path / relative_path).resolve()
        try:
            candidate.relative_to(repo.path)
        except ValueError as exc:
            raise RepositoryAccessError("Le chemin sort du repository autorisé") from exc
        return candidate

    @staticmethod
    def _excluded(relative: Path, patterns: tuple[str, ...]) -> bool:
        return any(
            fnmatch.fnmatch(relative.as_posix(), pattern)
            or any(fnmatch.fnmatch(part, pattern) for part in relative.parts)
            for pattern in patterns
        )

    def iter_files(self, name: str) -> Iterator[Path]:
        repo = self.repository(name)
        if not repo.path.is_dir():
            return
        for path in repo.path.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(repo.path)
            if self._excluded(relative, _SENSITIVE_PATTERNS) or self._excluded(relative, repo.exclude):
                continue
            if not any(fnmatch.fnmatch(path.name, pattern) for pattern in repo.include):
                continue
            try:
                if path.stat().st_size <= self.max_file_bytes:
                    yield path
            except OSError:
                continue

    def list_files(self, name: str, limit: int = 200) -> list[str]:
        repo = self.repository(name)
        return [str(path.relative_to(repo.path)) for path in self.iter_files(name)][:limit]

    def read_text(self, name: str, relative_path: str, start_line: int = 1, end_line: int = 240) -> str:
        if start_line < 1 or end_line < start_line or end_line - start_line > 500:
            raise RepositoryAccessError("Plage de lignes invalide (maximum 500 lignes)")
        path = self._safe_path(name, relative_path)
        if not path.is_file() or path.stat().st_size > self.max_file_bytes:
            raise RepositoryAccessError("Fichier absent ou trop volumineux")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(f"{number}: {lines[number - 1]}" for number in range(start_line, min(end_line, len(lines)) + 1))

    def git_status(self, name: str) -> str:
        repo = self.repository(name)
        if not (repo.path / ".git").exists():
            return "Ce dossier n'est pas un repository Git."
        completed = subprocess.run(
            ["git", "status", "--short"],
            cwd=repo.path,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return completed.stdout.strip() or "Aucune modification locale."

