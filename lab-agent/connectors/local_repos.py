from __future__ import annotations

import fnmatch
import json
import re
import subprocess
from pathlib import Path
from typing import Iterator

from config.settings import RepositorySettings


# These patterns are always denied, even if a repository configuration omits them.
_SENSITIVE_PATTERNS = (
    ".env", ".env.*", ".aws", ".ssh", ".secrets", ".streamlit", "secrets.*", "credentials*",
    "*.pem", "*.key", "id_rsa", "id_ed25519",
)
_NOTEBOOK_SIZE_FACTOR = 20
# A quoted literal assigned to a password/secret/token/API-key name, e.g.
# os.environ['SMB_PASSWORD'] = "..."  or  password: "..."  (2026-12-17: a NAS password is
# hard-coded in two db_builder notebooks). The value is masked in everything the agent reads
# or indexes; references such as os.environ["SMB_PASSWORD"] are left untouched.
_SECRET_ASSIGNMENT = re.compile(
    r"""((?:password|passwd|pwd|secret|token|api[_-]?key)[\w-]*['"]?\s*\]?\s*[:=]\s*)(['"])([^'"\n]{3,})\2""",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    return _SECRET_ASSIGNMENT.sub(r"\1\2[REDACTED]\2", text)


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

    def _size_limit(self, path: Path) -> int:
        # Notebooks are mostly output images; only their cell sources are indexed and read.
        return self.max_file_bytes * _NOTEBOOK_SIZE_FACTOR if path.suffix == ".ipynb" else self.max_file_bytes

    @staticmethod
    def _git_files(root: Path) -> list[Path] | None:
        """Tracked and untracked-but-not-ignored files of a Git working copy, or None.

        Follows each repository's .gitignore, so virtualenvs, caches and data outputs in a
        working folder are never walked (ephys/pipeline holds ~77,000 virtualenv files)."""
        if not (root / ".git").exists():
            return None
        try:
            completed = subprocess.run(
                ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                cwd=root, capture_output=True, timeout=30, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        names = completed.stdout.decode("utf-8", errors="replace").split("\0")
        return [root / name for name in names if name]

    def iter_files(self, name: str) -> Iterator[Path]:
        repo = self.repository(name)
        if not repo.path.is_dir():
            return
        candidates = self._git_files(repo.path)
        for path in candidates if candidates is not None else repo.path.rglob("*"):
            relative = path.relative_to(repo.path)
            if self._excluded(relative, _SENSITIVE_PATTERNS) or self._excluded(relative, repo.exclude):
                continue
            if not any(fnmatch.fnmatch(path.name, pattern) for pattern in repo.include):
                continue
            try:
                if path.is_file() and path.stat().st_size <= self._size_limit(path):
                    yield path
            except OSError:
                continue

    def read_document(self, path: Path) -> str:
        """Text of a file as the agent sees it: notebooks become their cell sources."""
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix != ".ipynb":
            return redact_secrets(text)
        try:
            cells = json.loads(text).get("cells") or []
        except (ValueError, AttributeError):
            return redact_secrets(text)
        parts = []
        for number, cell in enumerate(cells, start=1):
            source = cell.get("source") or ""
            source = "".join(source) if isinstance(source, list) else str(source)
            parts.append(f"# %% [{cell.get('cell_type', 'code')}] cell {number}\n{source.rstrip()}")
        return redact_secrets("\n\n".join(parts) + "\n")

    def list_files(self, name: str, limit: int = 200) -> list[str]:
        repo = self.repository(name)
        return [str(path.relative_to(repo.path)) for path in self.iter_files(name)][:limit]

    def read_text(self, name: str, relative_path: str, start_line: int = 1, end_line: int = 240) -> str:
        if start_line < 1 or end_line < start_line or end_line - start_line > 500:
            raise RepositoryAccessError("Plage de lignes invalide (maximum 500 lignes)")
        path = self._safe_path(name, relative_path)
        relative = path.relative_to(self.repository(name).path)
        if self._excluded(relative, _SENSITIVE_PATTERNS):
            raise RepositoryAccessError("Fichier sensible: lecture refusée")
        if not path.is_file() or path.stat().st_size > self._size_limit(path):
            raise RepositoryAccessError("Fichier absent ou trop volumineux")
        lines = self.read_document(path).splitlines()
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

