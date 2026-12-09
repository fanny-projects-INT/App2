"""Progression plots: one linear trend for Training 2 (yellow) and one for Task (red)."""

import unittest

import numpy as np

from dashboard.plots.behavior_figures import STAGE_TREND_COLORS, stage_trend_traces


class StageTrendTests(unittest.TestCase):
    def test_one_fit_per_stage_on_its_own_sessions(self):
        x = np.arange(1, 9)
        protocols = np.array([1, 2, 2, 2, 3, 3, 3, 4])
        values = np.array([9, 1, 2, 3, 10, 8, 6, 50], dtype=float)
        traces = {trace.name: trace for trace in stage_trend_traces(x, values, protocols)}
        self.assertEqual(set(traces), {"Training 2 trend", "Task trend"})
        np.testing.assert_allclose(traces["Training 2 trend"].x, [2, 4])
        np.testing.assert_allclose(traces["Training 2 trend"].y, [1, 3])
        np.testing.assert_allclose(traces["Task trend"].y, [10, 6])
        self.assertEqual(traces["Training 2 trend"].line.color, STAGE_TREND_COLORS[2])
        self.assertEqual(traces["Task trend"].line.color, STAGE_TREND_COLORS[3])

    def test_stage_with_a_single_session_has_no_trend(self):
        traces = stage_trend_traces([1, 2, 3], [1., 2., 3.], [2, 3, 3])
        self.assertEqual([trace.name for trace in traces], ["Task trend"])


if __name__ == "__main__":
    unittest.main()
