"""Which folder a probe's spike-sorting results are read from (reprocessed ephys/ vs coregistration_db)."""

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from dashboard import ephys


def _touch(path: Path, when: datetime | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    if when is not None:
        stamp = when.timestamp()
        os.utime(path, (stamp, stamp))


class ResultPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.session = root / "coregistration_db" / "VF001" / "2026_04_01"
        self.results = root / "ephys"
        patch = mock.patch.object(ephys, "RESULTS_ROOT", self.results)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        ephys._results_session_dir.cache_clear()

    def test_reprocessed_results_win_but_histology_stays(self):
        _touch(self.session / "alf" / "probe00" / "spikes.times.npy", datetime(2026, 10, 1))
        _touch(self.session / "alf" / "probe00" / "channel_locations.json")
        new = self.results / "VF001" / "2026_04_01"
        _touch(new / "alf" / "probe00" / "spikes.times.npy")
        _touch(new / "bombcell" / "probe00" / "bombcell_labels.csv")

        self.assertEqual(ephys.result_path(self.session, "alf", "probe00", "spikes.times.npy"),
                         new / "alf" / "probe00" / "spikes.times.npy")
        self.assertEqual(ephys.result_path(self.session, "spikepack", "probe00.zarr"),
                         new / "spikepack" / "probe00.zarr")
        self.assertEqual(ephys.result_path(self.session, "alf", "probe00", "channel_locations.json"),
                         self.session / "alf" / "probe00" / "channel_locations.json")
        self.assertEqual(ephys.result_path(self.session, "auto_alignment", "probe00"),
                         self.session / "auto_alignment" / "probe00")
        self.assertEqual(ephys.results_status(self.session, "probe00"), "reprocessed")

    def test_original_results_are_dated(self):
        _touch(self.session / "alf" / "probe00" / "spikes.times.npy", datetime(2026, 9, 1))
        _touch(self.session / "alf" / "probe01" / "spikes.times.npy", datetime(2026, 10, 1))
        self.assertEqual(ephys.result_path(self.session, "alf", "probe00"), self.session / "alf" / "probe00")
        self.assertEqual(ephys.results_status(self.session, "probe00"), "original")
        self.assertEqual(ephys.results_status(self.session, "probe01"), "outdated")
        self.assertEqual(ephys.results_status(self.session, "probe02"), "missing")

    def test_incomplete_reprocessing_is_ignored(self):
        _touch(self.session / "alf" / "probe00" / "spikes.times.npy", datetime(2026, 10, 1))
        _touch(self.results / "VF001" / "2026_04_01" / "alf" / "probe00" / "spikes.times.npy")  # no Bombcell yet
        self.assertEqual(ephys.results_status(self.session, "probe00"), "outdated")


if __name__ == "__main__":
    unittest.main()
