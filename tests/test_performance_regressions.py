"""Run with: python -m unittest discover -s tests"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

class PerformanceRegressionTests(unittest.TestCase):
    def test_vectorized_bins_match_indexed_accumulation(self):
        rng = np.random.default_rng(42)
        rows = rng.integers(0, 384, 100_000)
        bins = rng.integers(0, 300, len(rows))
        expected = np.zeros((384, 300))
        np.add.at(expected, (rows, bins), 1)
        actual = np.bincount(rows * 300 + bins, minlength=expected.size).reshape(expected.shape)
        np.testing.assert_array_equal(actual, expected)

    def test_analysis_preserves_counts_and_activity(self):
        from dashboard.ephys import load_probe_analysis
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            probe = session / 'alf' / 'probe00'
            labels = session / 'bombcell' / 'probe00'
            probe.mkdir(parents=True); labels.mkdir(parents=True)
            locations = probe / 'channel_locations.json'
            locations.write_text(json.dumps({f'channel_{i}': {'axial': i*20, 'brain_region': 'MOs'} for i in range(12)}))
            pd.DataFrame({'bombcell_label': ['good'] * 12}).to_csv(labels / 'bombcell_labels.csv')
            np.save(probe / 'clusters.channels.npy', np.arange(12))
            # Cross the chunk boundary and include out-of-range clusters.
            clusters = np.arange(1_000_019) % 14 - 1
            times = np.linspace(0, 100, len(clusters))
            np.save(probe / 'spikes.times.npy', times)
            np.save(probe / 'spikes.clusters.npy', clusters)
            result = load_probe_analysis(str(locations), (), on_site_arrival_times=[20., 40.])
            expected = np.bincount(clusters[(clusters >= 0) & (clusters < 12)], minlength=12)
            np.testing.assert_array_equal(result['units']['num_spikes'], expected)
            np.testing.assert_allclose(result['units']['firing_rate'], expected/100)
            self.assertIsNotNone(result['activity_heatmap'])
            self.assertIsNotNone(result['regional_activity'])
            self.assertEqual(result['peri_bout']['arrival_count'], 2)

if __name__ == '__main__':
    unittest.main()
