import unittest
from pathlib import Path

from catalog.guide import ScientificGuide


class ScientificGuideTests(unittest.TestCase):
    def setUp(self):
        self.guide = ScientificGuide(Path(__file__).resolve().parents[1] / "knowledge" / "data_catalog.yaml")

    def test_known_sources_and_relationships(self):
        for source in ("behavior", "behavior_metrics", "openfield", "ephys", "alyx"):
            self.assertTrue(self.guide.source(source)["semantics"])
        self.assertTrue(self.guide.search("Mouse_ID subject join"))

    def test_search_finds_metric_and_provenance(self):
        found = self.guide.search("rewarded lick rate", source="behavior")
        self.assertTrue(any("rewarded_lick_rate" in entry["entry"] for entry in found))
        self.assertTrue(any(entry["content"] for entry in found))

    def test_search_finds_source_specific_interpretation(self):
        cases = (
            ("dark box keypoints", "behavior_metrics", "ldt_sessions"),
            ("Bombcell good unit", "ephys", "good_unit"),
            ("Alyx session duration trials", "alyx", "session_normalization"),
            ("social interaction alone visitor", "openfield", "social_interaction_session"),
        )
        for query, source, expected_entry in cases:
            with self.subTest(source=source, query=query):
                found = self.guide.search(query, source=source)
                self.assertTrue(any(expected_entry in item["entry"] for item in found))


if __name__ == "__main__":
    unittest.main()
