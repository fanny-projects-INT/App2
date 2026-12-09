import unittest

from dashboard.alyx_normalization import _probabilities, session_to_row


class NormalizeSessionTests(unittest.TestCase):
    def test_flattens_current_gui_session_and_derives_bout_rate(self):
        row = session_to_row({
            "session_id": "session-id",
            "mouse_id": "VF101",
            "start_time": "2026-09-30T10:00:00",
            "end_time": "2026-09-30T10:20:00",
            "session_number": 2,
            "protocol": "Task",
            "session_type": "Experiment",
            "n_correct_trials": 15,
            "n_trials": 20,
            "narrative": "Calm session.",
            "location": "rig2",
            "experimentalists": ["experimenter"],
            "poop_actions": [{"narrative": "3 poop samples collected.", "json": {}}],
            "session_json": {
                "trials": {"total": 20, "valid": 18, "correct": 15},
                "reward_rate": 0.6,
                "water_administration": {"manual": 2, "reward": 12, "total": 14},
                "virtual_foraging": {
                    "recording_type": "2",
                    "reward_probability": "0.9",
                    "switch_probability": "0.1",
                    "rig_number": "2",
                },
            },
        })
        self.assertEqual(row["date"], "2026-09-30")
        self.assertEqual(row["experimentalist"], "experimenter")
        self.assertEqual(row["recording_type"], "Neuropixel")
        self.assertEqual(row["training_type"], "Task")
        self.assertEqual(row["session_probabilities"], "90/10")
        self.assertEqual(row["valid_bouts"], 18.0)
        self.assertEqual(row["poops_number"], 3.0)
        self.assertEqual(row["bout_rate_per_min"], 1.0)
        self.assertEqual(row["session_comments"], "Calm session.")

    def test_missing_historical_fields_remain_empty(self):
        row = session_to_row({
            "mouse_id": "VF074",
            "protocol": "OFT",
            "session_json": {},
            "experimentalists": [],
        })
        self.assertIsNone(row["licks"])
        self.assertIsNone(row["tube"])
        self.assertIsNone(row["headfix"])
        self.assertIsNone(row["comfort_on_treadmill"])

    def test_vft_duration_takes_priority_over_alyx_elapsed_time(self):
        row = session_to_row({
            "mouse_id": "VF101",
            "start_time": "2026-09-30T10:00:00",
            "end_time": "2026-09-30T10:20:00",
            "protocol": "Task",
            "session_json": {
                "virtual_foraging": {"duration_minutes": 12.5},
            },
        })
        self.assertEqual(row["session_duration_min"], 12.5)

    def test_duration_seconds_are_converted_to_minutes(self):
        row = session_to_row({
            "mouse_id": "VF101",
            "start_time": "2026-09-30T10:00:00",
            "end_time": "2026-09-30T10:20:00",
            "protocol": "Task",
            "session_json": {
                "virtual_foraging": {"session_duration_seconds": 750},
            },
        })
        self.assertEqual(row["session_duration_min"], 12.5)

    def test_duration_is_reconstructed_from_alyx_bout_rate_before_elapsed_time(self):
        row = session_to_row({
            "mouse_id": "VF090",
            "start_time": "2026-10-30T11:01:28",
            "end_time": "2026-10-30T15:26:39.810455",
            "protocol": "Task",
            "n_trials": 49,
            "session_json": {"bout_rate": 0.8328713371474707},
        })
        self.assertAlmostEqual(row["session_duration_min"], 58.833, places=3)

    def test_probability_formats_are_consistent(self):
        self.assertEqual(
            _probabilities({}, {"reward_probability": 0.9, "switch_probability": 0.3}),
            "90/30",
        )
        self.assertEqual(_probabilities({}, {"probas": "90/30; 45/15"}), "90/30 · 45/15")
        self.assertEqual(_probabilities({}, {"probas": "90/00 -blue"}), "90/00 · Blue")
    def test_current_virtual_foraging_welfare_and_blocks_are_preserved(self):
        row = session_to_row({
            "protocol": "Task",
            "session_json": {"virtual_foraging": {
                "blocks": {"reward_probabilities": ["0.9", "0.45"], "switch_probabilities": ["0.1", "0.15"]},
                "poop_number": 0, "tube_cooperation": "high", "headfix_cooperation": "high",
                "treadmill_comfort": "high", "vr_type": "1", "corridor_gradient_enabled": False,
            }},
        })
        self.assertEqual(row["session_probabilities"], "90/10 · 45/15")
        self.assertEqual(row["poops_number"], 0)
        self.assertEqual(row["tube"], "high")
        self.assertEqual(row["headfix"], "high")
        self.assertEqual(row["comfort_on_treadmill"], "high")
        self.assertEqual(row["vr_type"], "1")
        self.assertFalse(row["corridor_gradient_enabled"])


if __name__ == "__main__":
    unittest.main()

