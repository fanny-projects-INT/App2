"""Session video lookup when several raw folders share date and version."""

import tempfile
import unittest
from pathlib import Path

from backend.behavior_bridge import BehaviorService


class _Service(BehaviorService):
    def __init__(self, root, protocol):
        super().__init__(Path("unused.feather"), root)
        self._protocol = protocol

    def _session_protocol(self, mouse, date, version):
        return self._protocol


class SessionVideoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in ("2026-12-04_1_spontaneous_task", "2026-12-04_1_Task"):
            folder = self.root / "VF097" / name
            folder.mkdir(parents=True)
            (folder / f"CompressedCam_VF097_{name}.preview.mp4").write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def test_task_session_uses_the_task_folder_not_the_spontaneous_one(self):
        video = _Service(self.root, 3).session_video("VF097", "2026-12-04", "1")
        self.assertEqual(video.parent.name, "2026-12-04_1_Task")

    def test_unknown_protocol_still_skips_spontaneous_folders(self):
        video = _Service(self.root, None).session_video("VF097", "2026-12-04", "1")
        self.assertEqual(video.parent.name, "2026-12-04_1_Task")


if __name__ == "__main__":
    unittest.main()
