import tempfile
import unittest
from pathlib import Path

from catalog.ephys_inventory import inventory


class EphysInventoryTests(unittest.TestCase):
    def test_sessions_probes_and_locations_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for probe in ("probe00", "probe01"):
                path = root / "VF001" / "2026_01_02" / "alf" / probe
                path.mkdir(parents=True)
                (path / "spikes.times.npy").touch()
            (root / "VF001" / "2026_01_02" / "alf" / "probe00" / "channel_locations.json").touch()
            location_only = root / "VF002" / "2026_01_03" / "alf" / "probe00"
            location_only.mkdir(parents=True)
            (location_only / "channel_locations.json").touch()
            result = inventory(root)
            self.assertEqual(result["recording_probe_count"], 2)
            self.assertEqual(result["recording_session_count"], 1)
            self.assertEqual(result["recording_mouse_count"], 1)
            self.assertEqual(result["channel_location_probe_count"], 2)
            self.assertEqual(result["inventory_probe_count"], 3)


if __name__ == "__main__":
    unittest.main()
