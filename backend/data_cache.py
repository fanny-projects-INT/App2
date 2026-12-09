"""Persistent snapshots of slow data sources, refreshed in the background.

Every expensive, lab-wide read (NAS folder scans, Alyx lab queries, the mouse
catalog) is registered here as a named loader. Requests are served from the
last snapshot, which is kept in memory and saved to disk, so the API answers
immediately even right after a restart. A background thread reruns every
loader periodically (30 minutes by default); a failed refresh keeps the
previous snapshot.

The behavior Feather file is mirrored to the local disk by the same cycle,
only when its size or modification time changed on the NAS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import logging
import os
from pathlib import Path
import pickle
import shutil
import threading
import time
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "snapshots"
DEFAULT_REFRESH_MINUTES = 30
SNAPSHOT_FORMAT = 1


def refresh_interval_seconds() -> float:
    try:
        minutes = float(os.getenv("APP_REFRESH_MINUTES", DEFAULT_REFRESH_MINUTES))
    except ValueError:
        minutes = DEFAULT_REFRESH_MINUTES
    return max(minutes, 1.0) * 60


@dataclass
class _Entry:
    loader: Callable[[], Any]
    value: Any = None
    loaded: bool = False
    updated_at: float | None = None
    duration: float | None = None
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class SnapshotStore:
    """Named snapshots of slow loaders.

    With ``directory=None`` the store is a pass-through: every ``get`` calls
    the loader directly. Tests use this mode so they never see saved data.
    """

    def __init__(self, directory: Path | None = None, interval_seconds: float | None = None):
        self.directory = directory
        self.interval_seconds = interval_seconds or refresh_interval_seconds()
        self._entries: dict[str, _Entry] = {}
        self._hooks: list[Callable[[], None]] = []
        self._refresh_lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self.refreshing = False
        self.last_cycle_at: float | None = None

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    def register(self, name: str, loader: Callable[[], Any]) -> None:
        """Register a loader. Loaders refresh in registration order."""
        self._entries[name] = _Entry(loader)

    def add_refresh_hook(self, hook: Callable[[], None]) -> None:
        """Run ``hook`` at the start of every refresh cycle (e.g. mirror files, drop caches)."""
        self._hooks.append(hook)

    # -- reading -----------------------------------------------------------------

    def get(self, name: str) -> Any:
        entry = self._entries[name]
        if not self.enabled:
            return entry.loader()
        if entry.loaded:
            return entry.value
        with entry.lock:
            if not entry.loaded and not self._load_from_disk(name, entry):
                self._run_loader(name, entry)
            if not entry.loaded:
                raise RuntimeError(entry.error or f"{name} is unavailable")
            return entry.value

    def status(self) -> dict:
        def stamp(value: float | None) -> str | None:
            return datetime.fromtimestamp(value).isoformat(timespec="seconds") if value else None

        return {
            "enabled": self.enabled,
            "refreshing": self.refreshing,
            "interval_minutes": round(self.interval_seconds / 60),
            "last_refresh": stamp(self.last_cycle_at),
            "next_refresh": stamp(self.last_cycle_at + self.interval_seconds) if self.last_cycle_at else None,
            "sources": {
                name: {
                    "updated_at": stamp(entry.updated_at),
                    "seconds": round(entry.duration, 1) if entry.duration is not None else None,
                    "error": entry.error,
                }
                for name, entry in self._entries.items()
            },
        }

    # -- refreshing --------------------------------------------------------------

    def refresh(self) -> None:
        """Rerun every loader now. Concurrent calls wait for the running cycle."""
        if not self.enabled:
            return
        with self._refresh_lock:
            self.refreshing = True
            try:
                for hook in self._hooks:
                    try:
                        hook()
                    except Exception:  # noqa: BLE001 - a hook must never stop the cycle
                        LOGGER.exception("Refresh hook failed")
                for name, entry in self._entries.items():
                    with entry.lock:
                        self._run_loader(name, entry)
                self.last_cycle_at = time.time()
            finally:
                self.refreshing = False

    def update(self, name: str, change: Callable[[Any], Any]) -> None:
        """Apply ``change`` to a loaded snapshot and save it (a small edit made from the app,
        instead of rerunning a slow loader). Does nothing when the store is a pass-through."""
        if not self.enabled:
            return
        entry = self._entries[name]
        with entry.lock:
            if not entry.loaded:
                return
            entry.value = change(entry.value)
            entry.updated_at = time.time()
            self._save_to_disk(name, entry)

    def request_refresh(self) -> None:
        """Ask the background thread to refresh as soon as possible."""
        self._wake.set()

    def start(self) -> None:
        """Start the background refresher (first cycle runs immediately)."""
        if not self.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="snapshot-refresh", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def _initial_delay(self) -> float:
        """Skip the startup refresh while every saved snapshot is younger than the interval."""
        stamps = []
        for name, entry in self._entries.items():
            with entry.lock:
                if not entry.loaded:
                    self._load_from_disk(name, entry)
            if not entry.loaded or entry.updated_at is None:
                return 0.0
            stamps.append(entry.updated_at)
        if not stamps:
            return 0.0
        self.last_cycle_at = min(stamps)
        return max(0.0, self.interval_seconds - (time.time() - self.last_cycle_at))

    def _loop(self) -> None:
        delay = self._initial_delay()
        if delay and self._wake.wait(delay) and self._stop.is_set():
            return
        while not self._stop.is_set():
            self._wake.clear()
            try:
                self.refresh()
            except Exception:  # noqa: BLE001
                LOGGER.exception("Snapshot refresh failed")
            self._wake.wait(self.interval_seconds)

    # -- internals ---------------------------------------------------------------

    def _path(self, name: str) -> Path:
        return self.directory / f"{name}.pkl"

    def _run_loader(self, name: str, entry: _Entry) -> None:
        started = time.time()
        try:
            value = entry.loader()
        except Exception as error:  # noqa: BLE001 - keep the previous snapshot
            entry.error = f"{type(error).__name__}: {error}"
            LOGGER.warning("Refreshing %s failed: %s", name, entry.error)
            return
        entry.value, entry.loaded, entry.error = value, True, None
        entry.updated_at, entry.duration = time.time(), time.time() - started
        self._save_to_disk(name, entry)

    def _load_from_disk(self, name: str, entry: _Entry) -> bool:
        try:
            with self._path(name).open("rb") as handle:
                payload = pickle.load(handle)
            if payload.get("format") != SNAPSHOT_FORMAT:
                return False
        except FileNotFoundError:
            return False
        except Exception as error:  # noqa: BLE001 - a corrupt snapshot is just ignored
            LOGGER.warning("Ignoring unreadable snapshot %s: %s", name, error)
            return False
        entry.value, entry.loaded = payload["value"], True
        entry.updated_at = payload.get("updated_at")
        return True

    def _save_to_disk(self, name: str, entry: _Entry) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary = self._path(name).with_suffix(f".{os.getpid()}.tmp")
            with temporary.open("wb") as handle:
                pickle.dump({"format": SNAPSHOT_FORMAT, "updated_at": entry.updated_at, "value": entry.value},
                            handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, self._path(name))
        except Exception as error:  # noqa: BLE001 - memory snapshot still serves requests
            LOGGER.warning("Could not save snapshot %s: %s", name, error)


# -- local mirror of the behavior Feather file --------------------------------------

_MIRRORS: dict[Path, Path] = {}


def _signature_file(mirror: Path) -> Path:
    return mirror.with_name(mirror.name + ".source")


def _source_signature(source: Path) -> str:
    stat = source.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def register_mirror(source: Path, mirror: Path) -> None:
    """Serve ``source`` from ``mirror`` once a mirror copy exists."""
    _MIRRORS[Path(source)] = Path(mirror)


def mirror_path(source: Path) -> Path:
    """Return the local copy of ``source`` when one is registered and present."""
    mirror = _MIRRORS.get(Path(source))
    if mirror is not None and mirror.is_file() and _signature_file(mirror).is_file():
        return mirror
    return Path(source)


def update_mirror(source: Path, mirror: Path) -> bool:
    """Copy ``source`` to ``mirror`` when it changed. Returns True when copied."""
    source, mirror = Path(source), Path(mirror)
    signature = _source_signature(source)
    stamp = _signature_file(mirror)
    if mirror.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == signature:
        return False
    mirror.parent.mkdir(parents=True, exist_ok=True)
    temporary = mirror.with_name(f"{mirror.name}.{os.getpid()}.tmp")
    shutil.copyfile(source, temporary)
    if _source_signature(source) != signature:
        temporary.unlink(missing_ok=True)
        raise OSError(f"{source} changed while it was being copied; retrying next cycle")
    # Readers memory-map the mirror: replacing a mapped file fails on Windows,
    # so the old copy is kept and retried at the next cycle in that case.
    try:
        os.replace(temporary, mirror)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    stamp.write_text(signature, encoding="utf-8")
    return True
