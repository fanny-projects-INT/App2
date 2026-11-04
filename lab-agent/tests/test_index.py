import tempfile
import unittest
from pathlib import Path

from config.settings import RepositorySettings
from connectors.local_repos import LocalRepositoryConnector
from rag.index import LocalCodeIndex


def make_components(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    settings = RepositorySettings(name="demo", path=repo, include=("*.py",))
    connector = LocalRepositoryConnector((settings,), max_file_bytes=10_000)
    index = LocalCodeIndex(tmp_path / "state" / "index.sqlite3")
    return repo, connector, index


class LocalCodeIndexTests(unittest.TestCase):
    def test_indexes_searches_updates_and_deletes(self):
        with tempfile.TemporaryDirectory() as folder:
            repo, connector, index = make_components(Path(folder))
            source = repo / "analysis.py"
            source.write_text("def spike_rate():\n    return 'neuron'\n", encoding="utf-8")
            first = index.index_repository(connector, "demo")
            self.assertEqual(first.updated, 1)
            self.assertEqual(index.search("spike rate")[0].path, "analysis.py")

            source.write_text("def behavior_score():\n    return 'mouse'\n", encoding="utf-8")
            second = index.index_repository(connector, "demo")
            self.assertEqual(second.updated, 1)
            self.assertTrue(index.search("behavior"))

            source.unlink()
            third = index.index_repository(connector, "demo")
            self.assertEqual(third.removed, 1)
            self.assertEqual(index.document_count(), 0)

    def test_second_index_is_incremental(self):
        with tempfile.TemporaryDirectory() as folder:
            repo, connector, index = make_components(Path(folder))
            (repo / "stable.py").write_text("stable_symbol = True\n", encoding="utf-8")
            index.index_repository(connector, "demo")
            report = index.index_repository(connector, "demo")
            self.assertEqual(report.scanned, 1)
            self.assertEqual(report.updated, 0)


if __name__ == "__main__":
    unittest.main()

