import tempfile
import unittest
from pathlib import Path

from config.settings import load_settings


class SettingsTests(unittest.TestCase):
    def test_paths_are_resolved_from_project_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config_dir = root / "config"
            config_dir.mkdir()
            (root / "repo").mkdir()
            config = config_dir / "settings.yaml"
            config.write_text(
                "workspace_dir: state\nrepositories:\n  - name: demo\n    path: repo\n",
                encoding="utf-8",
            )
            settings = load_settings(config)
            self.assertEqual(settings.workspace_dir, (root / "state").resolve())
            self.assertEqual(settings.repositories[0].path, (root / "repo").resolve())


if __name__ == "__main__":
    unittest.main()

