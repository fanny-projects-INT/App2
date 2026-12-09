import os
import tempfile
import time
import unittest
from pathlib import Path

from backend.data_cache import SnapshotStore, mirror_path, register_mirror, update_mirror


class SnapshotStoreTests(unittest.TestCase):
    def test_disabled_store_always_calls_the_loader(self):
        calls = []
        store = SnapshotStore(None)
        store.register("value", lambda: calls.append(1) or len(calls))
        self.assertEqual([store.get("value"), store.get("value")], [1, 2])

    def test_enabled_store_serves_the_snapshot_until_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            counter = iter(range(10))
            store = SnapshotStore(Path(directory))
            store.register("value", lambda: next(counter))
            self.assertEqual([store.get("value"), store.get("value")], [0, 0])
            store.refresh()
            self.assertEqual(store.get("value"), 1)

    def test_snapshot_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            first = SnapshotStore(Path(directory))
            first.register("value", lambda: {"mice": 85})
            first.get("value")
            restarted = SnapshotStore(Path(directory))
            restarted.register("value", lambda: self.fail("loader must not run after a restart"))
            self.assertEqual(restarted.get("value"), {"mice": 85})

    def test_update_edits_the_snapshot_without_running_the_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            store = SnapshotStore(Path(directory))
            store.register("value", lambda: calls.append(1) or {"items": [1, 2]})
            store.get("value")
            store.update("value", lambda value: {"items": value["items"] + [3]})
            self.assertEqual(store.get("value"), {"items": [1, 2, 3]})
            self.assertEqual(len(calls), 1)
            restarted = SnapshotStore(Path(directory))
            restarted.register("value", lambda: {"items": []})
            self.assertEqual(restarted.get("value"), {"items": [1, 2, 3]})

    def test_failed_refresh_keeps_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            results = iter([["ok"], RuntimeError("NAS offline")])

            def loader():
                value = next(results)
                if isinstance(value, Exception):
                    raise value
                return value

            store = SnapshotStore(Path(directory))
            store.register("value", loader)
            self.assertEqual(store.get("value"), ["ok"])
            store.refresh()
            self.assertEqual(store.get("value"), ["ok"])
            self.assertIn("NAS offline", store.status()["sources"]["value"]["error"])

    def test_startup_waits_while_saved_snapshots_are_recent(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SnapshotStore(Path(directory), interval_seconds=1800)
            store.register("value", lambda: 1)
            self.assertEqual(store._initial_delay(), 0.0)
            store.refresh()
            restarted = SnapshotStore(Path(directory), interval_seconds=1800)
            restarted.register("value", lambda: 1)
            self.assertGreater(restarted._initial_delay(), 1700)


class FeatherMirrorTests(unittest.TestCase):
    def test_mirror_copies_only_when_the_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "nas" / "db.feather"
            mirror = Path(directory) / "local" / "db.feather"
            source.parent.mkdir()
            source.write_bytes(b"v1")
            register_mirror(source, mirror)
            self.assertEqual(mirror_path(source), source)
            self.assertTrue(update_mirror(source, mirror))
            self.assertEqual(mirror_path(source), mirror)
            self.assertFalse(update_mirror(source, mirror))
            source.write_bytes(b"v2-longer")
            future = time.time() + 5
            os.utime(source, (future, future))
            self.assertTrue(update_mirror(source, mirror))
            self.assertEqual(mirror.read_bytes(), b"v2-longer")


if __name__ == "__main__":
    unittest.main()
