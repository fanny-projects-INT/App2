from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_INCLUDE = ("*.py", "*.md", "*.toml", "*.yaml", "*.yml", "*.txt")
DEFAULT_EXCLUDE = (
    ".git", ".venv", "__pycache__", "node_modules", ".lab-agent", ".secrets", ".streamlit",
)


@dataclass(frozen=True)
class RepositorySettings:
    name: str
    path: Path
    include: tuple[str, ...] = DEFAULT_INCLUDE
    exclude: tuple[str, ...] = DEFAULT_EXCLUDE


@dataclass(frozen=True)
class AppSettings:
    project_root: Path
    workspace_dir: Path
    repositories: tuple[RepositorySettings, ...]
    model: str | None = None
    max_file_bytes: int = 1_000_000
    search_limit: int = 8
    data_sources: tuple[dict[str, str], ...] = ()
    execution_enabled: bool = False
    execution_image: str = "python:3.12-slim"
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def database_path(self) -> Path:
        return self.workspace_dir / "index.sqlite3"


def _resolve(base: Path, value: str) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(value)))
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def load_settings(path: str | Path | None = None) -> AppSettings:
    config_path = Path(path or os.getenv("LAB_AGENT_CONFIG", "config/settings.yaml"))
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration absente: {config_path}. Copiez config/settings.example.yaml "
            "vers config/settings.yaml."
        )
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    root = config_path.parent.parent.resolve()
    repos = tuple(
        RepositorySettings(
            name=item["name"],
            path=_resolve(root, item["path"]),
            include=tuple(item.get("include", DEFAULT_INCLUDE)),
            exclude=tuple(item.get("exclude", DEFAULT_EXCLUDE)),
        )
        for item in data.get("repositories", [])
    )
    workspace = _resolve(root, data.get("workspace_dir", ".lab-agent"))
    model = os.getenv("LAB_AGENT_MODEL") or data.get("model")
    configured_sources = data.get("data_sources", [])
    env_sources = [
        {"name": "behavior", "kind": "feather", "path": r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather"},
        {"name": "behavior_metrics", "kind": "sqlite", "path": os.getenv("APP_BEHAVIOR_METRICS_DB", r"F:\behavior_metrics.sqlite")},
        {"name": "ephys", "kind": "directory", "path": os.getenv("APP_EPHYS_ROOT", r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db")},
        # Spike-sorting results written since 2026-12-10 (alf, bombcell, spikepack, ks, motion, shift).
        {"name": "ephys_results", "kind": "directory", "path": os.getenv("APP_EPHYS_RESULTS_ROOT", r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\ephys")},
        {"name": "openfield", "kind": "directory", "path": os.getenv("APP_OPENFIELD_ROOT", r"F:\Behavior")},
    ]
    sources = tuple(configured_sources or env_sources)
    execution = data.get("execution", {}) or {}
    return AppSettings(
        project_root=root,
        workspace_dir=workspace,
        repositories=repos,
        model=model,
        max_file_bytes=int(data.get("max_file_bytes", 1_000_000)),
        search_limit=int(data.get("search_limit", 8)),
        data_sources=sources,
        execution_enabled=bool(execution.get("enabled", False)),
        execution_image=str(execution.get("image", "python:3.12-slim")),
        raw=data,
    )

