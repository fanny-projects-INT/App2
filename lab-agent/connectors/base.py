from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable


class ReadOnlyDataConnector(ABC):
    """Minimal contract for future NAS, Alyx and repository connectors."""

    read_only: bool = True

    @abstractmethod
    def healthcheck(self) -> dict[str, object]:
        raise NotImplementedError

    @abstractmethod
    def iter_resources(self) -> Iterable[Path]:
        raise NotImplementedError

