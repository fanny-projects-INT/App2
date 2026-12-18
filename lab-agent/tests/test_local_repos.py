import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from config.settings import RepositorySettings
from connectors.local_repos import LocalRepositoryConnector, RepositoryAccessError


def connector_for(path: Path) -> LocalRepositoryConnector:
    settings = RepositorySettings(name="repo", path=path.resolve(), include=("*.py",))
    return LocalRepositoryConnector((settings,), max_file_bytes=10_000)


class LocalRepositoryConnectorTests(unittest.TestCase):
    def test_lists_and_reads_allowed_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "module.py").write_text("def answer():\n    return 42\n", encoding="utf-8")
            (root / "secret.bin").write_bytes(b"ignored")
            connector = connector_for(root)
            self.assertEqual(connector.list_files("repo"), ["module.py"])
            self.assertIn("return 42", connector.read_text("repo", "module.py"))

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder) / "repo"
            repo.mkdir()
            connector = connector_for(repo)
            with self.assertRaises(RepositoryAccessError):
                connector.read_text("repo", "../outside.py")

    def test_always_excludes_secret_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            secret_dir = root / ".streamlit"
            secret_dir.mkdir()
            (secret_dir / "secrets.toml").write_text("OPENAI_API_KEY='secret'", encoding="utf-8")
            (root / ".env").write_text("TOKEN=secret", encoding="utf-8")
            (root / "safe.py").write_text("value = 1", encoding="utf-8")
            settings = RepositorySettings(
                name="repo", path=root.resolve(), include=("*.py", "*.toml", ".env")
            )
            connector = LocalRepositoryConnector((settings,), max_file_bytes=10_000)
            self.assertEqual(connector.list_files("repo"), ["safe.py"])
            with self.assertRaises(RepositoryAccessError):
                connector.read_text("repo", ".env")

    def test_git_repository_follows_gitignore_and_keeps_untracked_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / ".gitignore").write_text(".venv-x/\n", encoding="utf-8")
            (root / ".venv-x").mkdir()
            (root / ".venv-x" / "site.py").write_text("x = 1", encoding="utf-8")
            (root / "new_module.py").write_text("y = 2", encoding="utf-8")
            self.assertEqual(connector_for(root).list_files("repo"), ["new_module.py"])

    def test_hard_coded_secrets_are_masked_but_references_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "conf.py").write_text(
                "os.environ['SMB_PASSWORD'] = \"hunter2-value\"\n"
                "api_key: 'abc12345'\n"
                "pw = os.environ[\"SMB_PASSWORD\"]\n",
                encoding="utf-8",
            )
            text = connector_for(root).read_text("repo", "conf.py", 1, 10)
            self.assertNotIn("hunter2-value", text)
            self.assertNotIn("abc12345", text)
            self.assertIn("[REDACTED]", text)
            self.assertIn('os.environ["SMB_PASSWORD"]', text)

    def test_notebook_is_read_as_cell_sources_without_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            notebook = {"cells": [
                {"cell_type": "markdown", "source": ["# Title"]},
                {"cell_type": "code", "source": ["import numpy\n", "print(1)"],
                 "outputs": [{"data": {"image/png": "A" * 50_000}}]},
            ]}
            (root / "nb.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
            settings = RepositorySettings(name="repo", path=root.resolve(), include=("*.ipynb",))
            connector = LocalRepositoryConnector((settings,), max_file_bytes=10_000)
            self.assertEqual(connector.list_files("repo"), ["nb.ipynb"])
            text = connector.read_text("repo", "nb.ipynb", 1, 50)
            self.assertIn("[code] cell 2", text)
            self.assertIn("print(1)", text)
            self.assertNotIn("AAAA", text)


if __name__ == "__main__":
    unittest.main()

