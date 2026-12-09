import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.catalog import CatalogService
from backend.alyx_bridge import AlyxService
from backend.config import Settings
from backend.main import create_app
from dashboard.auth import save_user


class MigrationApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.root = root
        behavior_db = root / "behavior.feather"
        pd.DataFrame(
            {
                "Mouse_ID": ["VF101", "VF101", "VF102", "VF000"],
                "Date": ["2026-01-01", "2026-02-03", "2025-12-10", "2027-01-01"],
                "Version": [1, 2, 1, 1],
                "Protocol": [1, 3, 2, 3],
            }
        ).to_feather(behavior_db)

        ephys_root = root / "ephys"
        location = ephys_root / "VF101" / "2026_02_04" / "alf" / "probe00" / "channel_locations.json"
        location.parent.mkdir(parents=True)
        location.write_text("{}", encoding="utf-8")

        openfield_root = root / "openfield"
        (openfield_root / "VF102" / "OFT" / "2026_01_15").mkdir(parents=True)
        settings = Settings(behavior_db, ephys_root, openfield_root)
        self.service = CatalogService(settings)
        class FakeAlyx:
            def lab_timeline(self):
                return [
                    {"date": "2026-02-03", "mouse": "VF101", "kind": "VFT", "label": "Task"},
                    {"date": "2026-02-04", "mouse": "VF101", "kind": "Ephys", "label": "NPH"},
                    {"date": "2026-01-15", "mouse": "VF102", "kind": "Arena", "label": "OFT"},
                ]
            def mouse_data(self, mouse):
                return {"available": False, "reason": "test"}

        self.client = TestClient(create_app(self.service, alyx_service=FakeAlyx()))

    def tearDown(self):
        self.temp.cleanup()

    def test_health_and_compact_mouse_list(self):
        self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})
        response = self.client.get("/api/mice")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual([item["mouse"] for item in payload["items"]], ["VF101", "VF102"])
        self.assertEqual(payload["totals"]["mice"], 2)
        self.assertEqual(payload["totals"]["single_insertions"], 1)
        self.assertEqual(payload["totals"]["double_insertions"], 0)
        self.assertTrue(any(event["kind"] == "Ephys" for event in payload["timeline"]))
        self.assertTrue(any(event["kind"] == "Arena" for event in payload["timeline"]))
        self.assertEqual(payload["timeline_source"], "Alyx")
        self.assertNotIn("dataframe", payload)

    def test_mouse_summary_combines_metadata_only(self):
        response = self.client.get("/api/mice/VF101/summary")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "mouse": "VF101",
                "latest_session": "2026-02-04",
                "behavior_sessions": 2,
                "task_sessions": 1,
                "ephys_sessions": 1,
                "openfield_sessions": 0,
                "protocol_counts": {"Training 1": 1, "Task": 1},
                "category_counts": {
                    "1st training": 1,
                    "2nd training": 0,
                    "Task": 1,
                    "Flexiflipping": 0,
                    "Arena": 0,
                },
            },
        )
        self.assertEqual(self.client.get("/api/mice/unknown/summary").status_code, 404)

    def test_production_auth_reuses_local_accounts(self):
        users_file = self.root / "users.json"
        save_user("alice", "a-secure-password", path=users_file)
        client = TestClient(create_app(self.service, require_auth=True, auth_users_file=users_file))
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/api/auth/me").status_code, 401)
        self.assertEqual(client.post("/api/auth/login", json={"username": "alice", "password": "wrong"}).status_code, 401)
        login = client.post("/api/auth/login", json={"username": "alice", "password": "a-secure-password"})
        self.assertEqual(login.status_code, 200)
        self.assertEqual(client.get("/api/auth/me").json()["username"], "alice")
        self.assertEqual(client.post("/api/auth/logout", json={}).status_code, 200)
        self.assertEqual(client.get("/api/auth/me").status_code, 401)

    def test_timeline_separates_training_and_neuropixels(self):
        self.assertEqual(AlyxService._timeline_kind("VF-1"), "1st training")
        self.assertEqual(AlyxService._timeline_kind("VF-2"), "2nd training")
        self.assertEqual(AlyxService._timeline_kind("Task", "1"), "NP habituation")
        self.assertEqual(AlyxService._timeline_kind("Task", "2"), "NP recording")

    def test_mouse_data_routes_expose_summaries_and_plotly_json(self):
        class FakeBehavior:
            def overview(self, mouse):
                return {"mouse": mouse, "cards": [], "protocol_counts": [], "timeline": []}
            def sessions(self, mouse):
                return [{"date": "2026-01-01", "version": "1", "protocol": "Task", "label": "session"}]
            def analysis(self, mouse):
                return {"data": [{"type": "scatter", "x": [1], "y": [2]}], "layout": {}}
            def session(self, mouse, date, version):
                return {"mouse": mouse, "date": date, "version": version, "cards": [], "figures": {}}

        root = Path(self.temp.name)
        service = CatalogService(Settings(root / "behavior.feather", root / "ephys", root / "openfield"))
        client = TestClient(create_app(service, FakeBehavior()))
        self.assertEqual(client.get("/api/mice/VF101/behavior").json()["mouse"], "VF101")
        self.assertEqual(len(client.get("/api/mice/VF101/behavior/sessions").json()["items"]), 1)
        figure = client.get("/api/mice/VF101/behavior/analysis").json()["figure"]
        self.assertEqual(figure["data"][0]["type"], "scatter")


if __name__ == "__main__":
    unittest.main()
