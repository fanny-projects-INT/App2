"""Alyx connection, shared per-account mouse cache and lab-wide queries.

No UI code: used by the FastAPI backend and by the legacy Streamlit view
(dashboard/alyx.py).
"""

from __future__ import annotations

import copy
import hashlib
import tomllib
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from threading import Condition, Lock, RLock
from time import monotonic

import pandas as pd

from dashboard.alyx_client import (
    DEFAULT_LAB, DEFAULT_URL, connect, load_raw_sessions, load_session_category_counts, load_session_timeline,
)
from dashboard.alyx_normalization import NORMALIZE_VERSION, normalize_sessions

SECRETS_FILE = Path(__file__).resolve().parents[1] / ".streamlit" / "secrets.toml"
INFO_CACHE_VERSION = 10
LAB_CACHE_SECONDS = 300


def secret_credentials() -> tuple[str, str]:
    """Server Alyx account from the [alyx] section of the secrets file, or empty strings."""
    try:
        config = tomllib.loads(SECRETS_FILE.read_text(encoding="utf-8")).get("alyx", {})
    except (OSError, tomllib.TOMLDecodeError):
        return "", ""
    return str(config.get("username", "")).strip(), str(config.get("password", ""))


def _safe_list(client, endpoint, subject):
    if endpoint not in client.rest_schemes.endpoints:
        return []
    try:
        return client.rest(endpoint, "list", subject=str(subject), no_cache=True) or []
    except Exception:
        try:
            return client.rest(endpoint, "list", nickname=str(subject), no_cache=True) or []
        except Exception:
            return []


def load_mouse_context(client, subject):
    return {
        "water_administrations": _safe_list(client, "water-administrations", subject),
        "water_restrictions": _safe_list(client, "water-restriction", subject),
        "surgeries": _safe_list(client, "surgeries", subject),
        "insertions": _safe_list(client, "insertions", subject),
        "chronic_insertions": _safe_list(client, "chronic-insertions", subject),
        "weighings": _safe_list(client, "weighings", subject),
    }


class InfoMouseCache:
    """Only the eight newest mice; older visits never enter this cache."""
    def __init__(self, client):
        self.client = client
        self.entries = {}
        self.pinned = ()
        self.lock = RLock()
        self.requests = Condition()
        self.active_request = False
        self.foreground_waiters = 0

    def set_recent(self, mice):
        with self.lock:
            self.pinned = tuple(mice[:8])
            self._trim()

    def _trim(self):
        older = [mouse for mouse in self.entries if mouse not in self.pinned]
        for mouse in older:
            self.entries.pop(mouse, None)

    @contextmanager
    def _request_slot(self, background):
        # Serialize Alyx access, but let the selected mouse jump the preload queue.
        with self.requests:
            if not background:
                self.foreground_waiters += 1
            try:
                self.requests.wait_for(lambda: not self.active_request and
                                       (not background or not self.foreground_waiters))
                self.active_request = True
            finally:
                if not background:
                    self.foreground_waiters -= 1
        try:
            yield
        finally:
            with self.requests:
                self.active_request = False
                self.requests.notify_all()

    def get(self, mouse, refresh=False, on_progress=None, _background=False):
        mouse = str(mouse)
        with self.lock:
            cached = self.entries.get(mouse)
            if (not refresh and cached is not None
                    and cached.get("version") == INFO_CACHE_VERSION
                    and cached.get("normalize_version") == NORMALIZE_VERSION):
                return cached
        with self._request_slot(_background):
            cached = self.entries.get(mouse)
            if (not refresh and cached is not None
                    and cached.get("version") == INFO_CACHE_VERSION
                    and cached.get("normalize_version") == NORMALIZE_VERSION):
                return cached
            cached = {
                "mouse": mouse,
                "version": INFO_CACHE_VERSION,
                "normalize_version": NORMALIZE_VERSION,
            }
            if on_progress:
                on_progress(f"Lecture du profil Alyx de {mouse}…")
            try:
                cached["subject"] = self.client.rest("subjects", "read", id=mouse, no_cache=True)
            except Exception as error:
                cached["subject"] = None
                cached["subject_error"] = str(error)
            if on_progress:
                on_progress(f"Récupération des sessions de {mouse}…")
            try:
                cached["rows"] = normalize_sessions(load_raw_sessions(self.client, DEFAULT_LAB, subject=mouse))
            except Exception as error:
                cached["rows"] = None
                cached["rows_error"] = str(error)
            if on_progress:
                on_progress(f"Récupération du suivi de {mouse}…")
            cached["context"] = load_mouse_context(self.client, mouse)
            cached["loaded_at"] = monotonic()
            with self.lock:
                if cached["rows"] is not None and mouse in self.pinned:
                    self.entries[mouse] = cached
                    self._trim()
            return cached

    def warm(self, mice, on_progress=None):
        for index, mouse in enumerate(mice, start=1):
            with self.lock:
                if mouse not in self.pinned:
                    continue
            if on_progress and mouse not in self.entries:
                on_progress(f"Préchargement Alyx : {index}/{len(mice)} souris — {mouse}…")
            self.get(mouse, _background=True)


_info_stores: dict[tuple, InfoMouseCache] = {}
_info_stores_lock = Lock()


def _configured_info_store(url, username, credential_key, password):
    """One shared cache per server account (at most four accounts kept)."""
    key = (url, username, credential_key)
    with _info_stores_lock:
        store = _info_stores.get(key)
        if store is None:
            store = InfoMouseCache(connect(url, username, password))
            _info_stores[key] = store
            while len(_info_stores) > 4:
                _info_stores.pop(next(iter(_info_stores)))
        return store


_configured_info_store.clear = _info_stores.clear


def _upgrade_info_store(store):
    """Migrate cached instances after hot reload without reconnecting to Alyx."""
    with store.lock:
        if not hasattr(store, "requests"):
            store.requests = Condition()
            store.active_request = False
            store.foreground_waiters = 0
        for cached in store.entries.values():
            # Empty results contain no normalized fields and remain valid across
            # normalizer upgrades. Non-empty legacy rows are fetched again.
            if cached.get("rows") == []:
                cached["version"] = INFO_CACHE_VERSION
                cached["normalize_version"] = NORMALIZE_VERSION
        if type(store) is not InfoMouseCache:
            store.__class__ = InfoMouseCache
            store._trim()
    return store


def server_info_store(username, password):
    fingerprint = hashlib.sha256(password.encode("utf-8")).hexdigest()
    return _upgrade_info_store(_configured_info_store(DEFAULT_URL, username, fingerprint, password))


def _ttl_cache(seconds, max_entries):
    """Small thread-safe time-based memoization; each caller gets its own copy."""
    def decorate(function):
        entries = {}
        lock = Lock()

        @wraps(function)
        def wrapper(*args):
            now = monotonic()
            with lock:
                hit = entries.get(args)
            if hit is not None and now - hit[0] < seconds:
                return copy.deepcopy(hit[1])
            value = function(*args)
            with lock:
                entries[args] = (now, value)
                while len(entries) > max_entries:
                    entries.pop(next(iter(entries)))
            return copy.deepcopy(value)

        wrapper.clear = entries.clear
        return wrapper
    return decorate


@_ttl_cache(LAB_CACHE_SECONDS, 4)
def _cached_lab_session_timeline(url, lab, username, credential_key, password, first_day=None):
    """Alyx timeline (last 30 days by default), including Task recording metadata."""
    store = _configured_info_store(url, username, credential_key, password)
    today = pd.Timestamp.now(tz="Europe/Paris").date()
    if first_day is None:
        first_day = (pd.Timestamp(today) - pd.Timedelta(days=29)).date().isoformat()
    return load_session_timeline(store.client, lab, first_day, today.isoformat())


def load_lab_session_timeline(first_day=None):
    """Read the configured lab's Alyx session index, or None when unavailable."""
    username, password = secret_credentials()
    if not username or not password:
        return None
    fingerprint = hashlib.sha256(password.encode("utf-8")).hexdigest()
    try:
        return _cached_lab_session_timeline(DEFAULT_URL, DEFAULT_LAB, username, fingerprint, password, first_day)
    except Exception:
        return None


@_ttl_cache(LAB_CACHE_SECONDS, 4)
def _cached_lab_session_category_counts(url, lab, username, credential_key, password):
    store = _configured_info_store(url, username, credential_key, password)
    return load_session_category_counts(store.client, lab)


def load_lab_session_category_counts():
    """Return all-history Alyx category totals per mouse."""
    username, password = secret_credentials()
    if not username or not password:
        return None
    fingerprint = hashlib.sha256(password.encode("utf-8")).hexdigest()
    try:
        return _cached_lab_session_category_counts(DEFAULT_URL, DEFAULT_LAB, username, fingerprint, password)
    except Exception:
        return None
