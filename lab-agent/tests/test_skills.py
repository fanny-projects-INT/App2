import tempfile
import unittest
from pathlib import Path

from skills.loader import discover_skills


class SkillLoaderTests(unittest.TestCase):
    def test_discovers_skill_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "example"
            folder.mkdir()
            (folder / "SKILL.md").write_text(
                "---\nname: scientific-review\n---\nDo it.", encoding="utf-8"
            )
            skills = discover_skills(root)
            self.assertEqual(len(skills), 1)
            self.assertEqual(skills[0].name, "scientific-review")


if __name__ == "__main__":
    unittest.main()

