import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import pandas as pd

from connectors.data_sources import DataAccessError, DataSource, ReadOnlyDataSources
from connectors.unified import UnifiedDataAccess


class FakeAlyx:
    def describe_schema(self):
        return {"endpoints": ["weighings"]}

    def query(self, resource, filters, limit):
        if resource != "weighings":
            raise ValueError("Unknown endpoint")
        return [{"weight": 20.0}, {"weight": 22.0}, {"weight": 24.0}][:limit]


class UnifiedTests(unittest.TestCase):
    def test_local_sources_and_directory_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            feather = root / "behavior.feather"
            pd.DataFrame({"mouse": ["a", "a", "b"], "score": [1.0, 3.0, 8.0]}).to_feather(feather)
            sqlite = root / "metrics.sqlite"
            with closing(sqlite3.connect(sqlite)) as db:
                db.execute("create table metrics (mouse text, score real)")
                db.executemany("insert into metrics values (?, ?)", [("a", 2), ("b", 4)])
                db.commit()
            files = root / "files"
            files.mkdir()
            pd.DataFrame({"mouse": ["a", "b"], "score": [5, 9]}).to_csv(files / "table.csv", index=False)
            access = UnifiedDataAccess(ReadOnlyDataSources((
                DataSource("behavior", feather, "feather"),
                DataSource("metrics", sqlite, "sqlite"),
                DataSource("coregistration", files, "directory"),
            )), FakeAlyx())
            self.assertIn("score", [col["name"] for col in access.describe("behavior")["columns"]])
            self.assertEqual(access.query("metrics", "metrics", {"mouse": "a"})["rows"][0]["score"], 2)
            self.assertEqual(access.aggregate("behavior", "", "score", filters={"mouse": "a"})["results"][0]["value"], 2)
            self.assertEqual(access.query("coregistration", "table.csv")["returned_rows"], 2)
            self.assertEqual(access.aggregate("coregistration", "table.csv", "score")["results"][0]["value"], 7)
            sql_result = access.query_sql(
                "coregistration",
                "SELECT mouse, SUM(score) AS score_sum FROM data GROUP BY mouse ORDER BY mouse",
                resource="table.csv",
                limit=1,
            )
            self.assertEqual(sql_result["rows"], [{"mouse": "a", "score_sum": 5}])
            self.assertTrue(sql_result["truncated"])
            self.assertIn("complete csv resource", sql_result["coverage"])
            with self.assertRaises(DataAccessError):
                access.query("coregistration", "../behavior.feather")
            with self.assertRaises(DataAccessError):
                access.query_sql(
                    "coregistration", "SELECT score FROM data", resource="../table.csv"
                )

    def test_sqlite_query_scans_full_database_and_is_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.execute("create table metrics (mouse text, protocol integer)")
                db.executemany(
                    "insert into metrics values (?, ?)",
                    [(f"mouse-{index % 12}", 3 if index % 4 == 0 else 2) for index in range(1200)],
                )
                db.commit()
            access = UnifiedDataAccess(
                ReadOnlyDataSources((DataSource("metrics", path, "sqlite"),)),
                FakeAlyx(),
            )

            result = access.query_sql(
                "metrics",
                "WITH task_rows AS (SELECT mouse FROM metrics WHERE protocol = 3) "
                "SELECT COUNT(DISTINCT mouse) AS mice FROM task_rows",
            )
            self.assertEqual(result["rows"], [{"mice": 3}])
            self.assertFalse(result["truncated"])
            self.assertIn("complete local database", result["coverage"])
            with self.assertRaises(sqlite3.DatabaseError):
                access.query_sql("metrics", "DELETE FROM metrics")

    def test_directory_glob_combines_ephys_style_csv_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for mouse, probe, cluster_ids in (
                ("mouse-a", "probe00", [1, 2]),
                ("mouse-b", "probe01", [3, 4, 5]),
            ):
                probe_folder = root / mouse / "2026_01_01" / "alf" / probe
                probe_folder.mkdir(parents=True)
                pd.DataFrame({
                    "cluster_id": cluster_ids,
                    "firing_rate": [1.5] * len(cluster_ids),
                }).to_csv(probe_folder / "clusters.metrics.csv", index=False)
            access = UnifiedDataAccess(
                ReadOnlyDataSources((DataSource("ephys", root, "directory"),)),
                FakeAlyx(),
            )

            result = access.query_sql(
                "ephys",
                "SELECT COUNT(*) AS units, COUNT(DISTINCT source_file) AS probes "
                "FROM data",
                resource="**/clusters.metrics.csv",
                limit=1,
            )
            self.assertEqual(result["rows"], [{"units": 5, "probes": 2}])
            self.assertIn("**/clusters.metrics.csv", result["resource"])
            with self.assertRaises(DataAccessError):
                access.query_sql(
                    "ephys", "SELECT COUNT(*) FROM data", resource="../**/clusters.metrics.csv"
                )

    def test_feather_sql_scans_full_database_and_limits_returned_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "behavior.feather"
            pd.DataFrame({
                "Mouse_ID": [f"mouse-{index % 12}" for index in range(1200)],
                "Protocol": [3 if index % 4 == 0 else 2 for index in range(1200)],
            }).to_feather(path)
            access = UnifiedDataAccess(
                ReadOnlyDataSources((DataSource("behavior", path, "feather"),)),
                FakeAlyx(),
            )

            result = access.query_sql(
                "behavior",
                "SELECT COUNT(DISTINCT Mouse_ID) AS mice FROM data WHERE Protocol = 3",
                limit=1,
            )
            self.assertEqual(result["rows"], [{"mice": 3}])
            self.assertFalse(result["truncated"])
            with self.assertRaises(DataAccessError):
                access.query_sql("behavior", "CREATE TABLE copied AS SELECT * FROM data")
            with self.assertRaises(DataAccessError):
                access.query_sql("behavior", "SELECT * FROM data LIMIT 10")

            rows = access.query_sql(
                "behavior", "SELECT Mouse_ID, Protocol FROM data", limit=10
            )
            self.assertEqual(rows["returned_rows"], 10)
            self.assertTrue(rows["truncated"])
            self.assertIn("complete feather resource", rows["coverage"])

    def test_alyx_aggregate_marks_partial_coverage(self):
        access = UnifiedDataAccess(ReadOnlyDataSources(()), FakeAlyx(), max_rows=2)
        result = access.aggregate("alyx", "weighings", "weight")
        self.assertEqual(result["results"][0]["value"], 21)
        self.assertIn("incomplete", result["coverage"])


if __name__ == "__main__":
    unittest.main()
