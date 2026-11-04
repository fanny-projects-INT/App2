import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from connectors.data_sources import DataSource, DataAccessError, ReadOnlyDataSources


class DataSourceTests(unittest.TestCase):
    def test_sqlite_is_read_only_and_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.sqlite"
            db = sqlite3.connect(path)
            try:
                db.execute("create table metrics (mouse text, score real)")
                db.executemany("insert into metrics values (?, ?)", [("m1", 1.0), ("m2", 2.0)])
                db.commit()
            finally:
                db.close()
            sources = ReadOnlyDataSources((DataSource("metrics", path, "sqlite"),), max_rows=1)
            self.assertEqual(len(sources.query_sqlite("metrics", "select * from metrics")), 1)
            with self.assertRaises(DataAccessError):
                sources.query_sqlite("metrics", "delete from metrics")

    def test_feather_filter_and_directory_listing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            feather = root / "behavior.feather"
            pd.DataFrame({"Mouse_ID": ["m1", "m2"], "score": [1, 2]}).to_feather(feather)
            (root / "session-1.bin").write_bytes(b"x")
            sources = ReadOnlyDataSources(
                (DataSource("behavior", feather, "feather"), DataSource("files", root, "directory"))
            )
            result = sources.query_feather("behavior", equals={"Mouse_ID": "m1"})
            self.assertEqual(result["total_rows"], 1)
            self.assertEqual(sources.list_files("files", "*.bin"), ["session-1.bin"])


if __name__ == "__main__":
    unittest.main()
