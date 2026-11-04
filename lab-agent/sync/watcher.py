from __future__ import annotations

import threading
import time
from collections.abc import Callable

from connectors.local_repos import LocalRepositoryConnector
from rag.index import IndexReport, LocalCodeIndex


class PollingSynchronizer:
    """Incremental polling synchronizer; safe to call before each user request."""

    def __init__(self, connector: LocalRepositoryConnector, index: LocalCodeIndex):
        self.connector = connector
        self.index = index
        self._lock = threading.Lock()

    def sync_once(self) -> list[IndexReport]:
        if not self._lock.acquire(blocking=False):
            return []
        try:
            return self.index.index_all(self.connector)
        finally:
            self._lock.release()

    def run_forever(self, interval_seconds: float = 5.0, on_sync: Callable | None = None) -> None:
        while True:
            reports = self.sync_once()
            if on_sync:
                on_sync(reports)
            time.sleep(interval_seconds)

