import unittest

from dashboard.alyx_client import load_raw_sessions, load_session_timeline


class FakeClient:
    def __init__(self):
        self.rest_schemes = type("Schemes", (), {"endpoints": ["sessions"]})()
        self.calls = []

    def rest(self, endpoint, action, **kwargs):
        self.calls.append((endpoint, action, kwargs))
        if (endpoint, action) == ("sessions", "list"):
            return [{"id": "session-id"}]
        if (endpoint, action) == ("sessions", "read"):
            return {
                "id": "session-id",
                "subject": "VF101",
                "start_time": "2026-09-30T10:00:00",
                "end_time": "2026-09-30T10:20:00",
                "number": 1,
                "task_protocol": "Task",
                "type": "Experiment",
                "n_correct_trials": 15,
                "n_trials": 20,
                "narrative": "Calm session.",
                "json": {"trials": {"valid": 18}},
                "location": "rig2",
                "users": ["experimenter"],
            }
        raise AssertionError((endpoint, action, kwargs))


class AlyxRestTests(unittest.TestCase):
    def test_loads_session_details_using_list_and_read_only(self):
        client = FakeClient()

        rows = load_raw_sessions(client, "cazetteslab")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["mouse_id"], "VF101")
        self.assertEqual(rows[0]["experimentalists"], ["experimenter"])
        self.assertEqual(rows[0]["poop_actions"], [])
        self.assertEqual(
            [(endpoint, action) for endpoint, action, _ in client.calls],
            [("sessions", "list"), ("sessions", "read")],
        )

    def test_recent_task_can_also_be_neuropixel_recording(self):
        class TimelineClient:
            def __init__(self):
                self.read_ids = []

            def rest(self, endpoint, action, **kwargs):
                if action == "list":
                    return [
                        {"id": "task", "subject": "VF092", "start_time": "2026-10-31T10:05:56", "task_protocol": "Task"},
                        {"id": "arena", "subject": "VF092", "start_time": "2026-10-31T14:00:00", "task_protocol": "OFT"},
                        {"id": "old", "subject": "VF092", "start_time": "2026-09-01T10:00:00", "task_protocol": "Task"},
                    ]
                self.read_ids.append(kwargs["id"])
                return {"json": {"virtual_foraging": {"recording_type": "2"}}}

        client = TimelineClient()
        rows = load_session_timeline(client, "cazetteslab", "2026-10-02", "2026-10-31")
        self.assertEqual(client.read_ids, ["task"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["protocol"], "Task")
        self.assertEqual(rows[0]["recording_type"], "2")
        self.assertIsNone(rows[1]["recording_type"])


if __name__ == "__main__":
    unittest.main()
