"""Lab bout definitions: correct, error, valid (= correct + error), missed."""

import unittest

import numpy as np
import pandas as pd

from dashboard.plots.behavior import (
    correct_bout_mask_from_row,
    count_correct_bouts,
    count_valid_bouts,
    error_bout_mask_from_row,
    extract_bout_timeline_data,
    prepare_session_arrays,
    valid_bout_mask_from_row,
)


def session():
    # Bouts 0..5: unclassified, correct, error, missed, manual reward, correct.
    return pd.Series({
        "Correct Bouts": np.array([False, True, False, False, False, True]),
        "Error Bouts": np.array([False, False, True, False, False, False]),
        "Missed Bouts": np.array([False, False, False, True, False, False]),
        "Manual Reward Bouts": np.array([False, False, False, False, True, False]),
        "Timestamps": np.arange(12, dtype=float),
        "Bout for Timestamps": np.repeat(np.arange(6), 2),
        "Times Rewarded Licks": [],
        "Times Non Rewarded Licks": [],
        "Rewards": np.array([1, 2, 3, 4, 5, 6], dtype=float),
        "Licks After": np.array([1, 2, 3, 4, 5, 6], dtype=float),
    }, dtype=object)


class BoutDefinitionTests(unittest.TestCase):
    def test_valid_is_correct_or_error(self):
        row = session()
        np.testing.assert_array_equal(correct_bout_mask_from_row(row), [0, 1, 0, 0, 0, 1])
        np.testing.assert_array_equal(error_bout_mask_from_row(row), [0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(valid_bout_mask_from_row(row), [0, 1, 1, 0, 0, 1])
        self.assertEqual(count_correct_bouts(row), 2)
        self.assertEqual(count_valid_bouts(row), 3)

    def test_target_length_pads_and_truncates(self):
        row = session()
        np.testing.assert_array_equal(valid_bout_mask_from_row(row, target_len=3), [0, 1, 1])
        np.testing.assert_array_equal(correct_bout_mask_from_row(row, target_len=8), [0, 1, 0, 0, 0, 1, 0, 0])
        self.assertEqual(count_valid_bouts(pd.Series({"Correct Bouts": [], "Error Bouts": []}, dtype=object)), 0)

    def test_timeline_labels_each_bout_outcome(self):
        data = extract_bout_timeline_data(session())
        self.assertEqual(list(data["outcome"]), ["Unclassified", "Correct", "Error", "Missed", "Manual reward", "Correct"])
        # Manual reward comes from the mask position, not from bout id 0 == False.
        np.testing.assert_array_equal(data["manual"], [0, 0, 0, 0, 1, 0])

    def test_session_timeline_draws_one_coloured_tick_per_bout_at_arrival(self):
        from dashboard.plots.behavior import BOUT_OUTCOME_COLORS
        from dashboard.plots.behavior_figures import build_behavior_session_plot

        row = session()
        # Travel i ends at the arrival of bout i+1.
        epochs = np.empty(5, dtype=object)
        for i in range(5):
            epochs[i] = np.array([1.5 + 2 * i, 1.8 + 2 * i])
        row["Traveling Epochs"] = epochs
        figure = build_behavior_session_plot(row, "session_timeline")
        ticks = {trace.name: trace for trace in figure.data if trace.showlegend is not False}
        self.assertEqual(set(ticks), {"Correct bout", "Error bout", "Missed bout", "Manual reward bout", "Unclassified bout"})
        self.assertEqual(ticks["Missed bout"].line.color, BOUT_OUTCOME_COLORS["Missed"])
        correct_x = [x for x in ticks["Correct bout"].x if x is not None and np.isfinite(x)]
        self.assertEqual(correct_x, [1.8, 1.8, 9.8, 9.8])
        # Bout 0 has no preceding travel: falls back to its first timestamp.
        self.assertEqual(ticks["Unclassified bout"].x[0], 0.0)

    def test_session_failure_analysis_uses_valid_bouts(self):
        rewards, failures, n_valid = prepare_session_arrays(session(), reward_cut=7)
        np.testing.assert_array_equal(rewards, [2, 3, 6])
        np.testing.assert_array_equal(failures, [2, 3, 6])
        self.assertEqual(n_valid, 3)


if __name__ == "__main__":
    unittest.main()
