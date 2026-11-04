from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .base import ReadOnlyDataConnector


class NasConnector(ReadOnlyDataConnector):
    """Future read-only NAS connector. Deliberately disabled in the MVP."""

    def healthcheck(self) -> dict[str, object]:
        return {"implemented": False, "read_only": True}

    def iter_resources(self) -> Iterable[Path]:
        raise NotImplementedError("Le connecteur NAS sera ajouté après validation des montages.")

