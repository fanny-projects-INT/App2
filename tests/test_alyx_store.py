import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from unittest.mock import patch

from dashboard import alyx_store
from dashboard.alyx_client import load_raw_sessions
from dashboard.alyx_store import INFO_CACHE_VERSION, InfoMouseCache, _upgrade_info_store, server_info_store


class Client:
    rest_schemes = type("Schemes", (), {"endpoints": ["sessions"]})()

    def __init__(self):
        self.calls = []

    def rest(self, endpoint, action, **kwargs):
        self.calls.append((endpoint, action, kwargs))
        if endpoint == "subjects":
            return {"nickname": kwargs["id"], "sex": "F"}
        if action == "list":
            return [{"id": kwargs["subject"]}]
        return {"id": kwargs["id"], "subject": kwargs["id"], "json": {},
                "start_time": "2026-09-30T10:00:00"}


class AlyxStoreTests(unittest.TestCase):
    def setUp(self):
        alyx_store._configured_info_store.clear()
        self.addCleanup(alyx_store._configured_info_store.clear)

    def test_recent_mice_are_pinned_and_account_caches_are_isolated(self):
        recent = tuple(f"VF{i}" for i in range(109, 101, -1))
        client = Client()
        store = InfoMouseCache(client)
        store.set_recent(recent)
        store.warm(recent)
        pinned = store.get("VF109")
        for i in range(20):
            store.get(f"older-{i}")
        self.assertEqual(len(store.entries), 8)
        calls = len(client.calls)
        self.assertIs(store.get("VF109"), pinned)
        self.assertEqual(len(client.calls), calls)
        self.assertTrue(all(mouse in store.entries for mouse in recent))
        other = InfoMouseCache(Client())
        self.assertEqual(other.entries, {})
        self.assertIsNot(other.get("VF109"), pinned)

    def test_server_account_reuses_cache_across_requests(self):
        client = Client()
        with patch("dashboard.alyx_store.connect", return_value=client) as connection:
            first = server_info_store("server-user", "secret")
            first.set_recent(("VF101",))
            cached = first.get("VF101")
            calls = len(client.calls)
            second = server_info_store("server-user", "secret")
            self.assertIs(first, second)
            self.assertIs(second.get("VF101"), cached)
            self.assertEqual(len(client.calls), calls)
            connection.assert_called_once()
            other = server_info_store("other-user", "secret")
            self.assertIsNot(other, first)

    def test_old_cache_instances_are_migrated_without_reconnecting(self):
        class OldCache:
            def warm(self, mice):
                pass
        old = OldCache()
        old.client = Client()
        old.lock = RLock()
        old.pinned = ("VF101",)
        old.entries = {"VF101": {"mouse": "VF101", "version": INFO_CACHE_VERSION, "rows": [], "subject": {}}}
        entries, client = old.entries, old.client
        migrated = _upgrade_info_store(old)
        self.assertIs(migrated, old)
        self.assertIsInstance(migrated, InfoMouseCache)
        self.assertIs(migrated.entries, entries)
        self.assertIs(migrated.client, client)
        progress = []
        migrated.warm(("VF101",), on_progress=progress.append)
        migrated.get("VF101", on_progress=progress.append)
        self.assertEqual(progress, [])
        self.assertEqual(client.calls, [])

    def test_cached_mouse_is_available_during_network_preload(self):
        store = InfoMouseCache(Client())
        store.set_recent(("VF101",))
        cached = store.get("VF101")
        with ThreadPoolExecutor(max_workers=1) as pool:
            with store._request_slot(True):
                # A cached read must not wait for the Alyx request slot.
                self.assertIs(pool.submit(store.get, "VF101").result(timeout=1), cached)

    def test_requests_only_selected_mouse(self):
        client = Client()
        rows = load_raw_sessions(client, subject="VF101")
        self.assertEqual(rows[0]["mouse_id"], "VF101")
        self.assertEqual(client.calls[0][2]["subject"], "VF101")
        self.assertTrue(all(action in {"read", "list"} for _, action, _ in client.calls))

    def test_lab_queries_are_cached_and_return_independent_copies(self):
        calls = []

        @alyx_store._ttl_cache(300, 2)
        def query(key):
            calls.append(key)
            return {"rows": [key]}

        first = query("a")
        first["rows"].append("mutated")
        self.assertEqual(query("a"), {"rows": ["a"]})
        self.assertEqual(calls, ["a"])
        query("b")
        query("c")
        query("a")
        self.assertEqual(calls, ["a", "b", "c", "a"])

    def test_missing_secrets_mean_no_lab_queries(self):
        with patch("dashboard.alyx_store.secret_credentials", return_value=("", "")):
            self.assertIsNone(alyx_store.load_lab_session_timeline())
            self.assertIsNone(alyx_store.load_lab_session_category_counts())


if __name__ == "__main__":
    unittest.main()
