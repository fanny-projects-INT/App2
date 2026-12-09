"""Numerical equivalence of the vectorised behavior counts with a reference implementation."""
import unittest
import numpy as np
from dashboard.plots.behavior import compute_failures, count_reward_per_bout, flatten_nested_times


def reference(row):
    failures, rewards = [], []
    ts, bouts = row['Timestamps'], row['Bout for Timestamps']
    if not len(ts) or not len(bouts): return failures, rewards
    rewarded = flatten_nested_times(row['Times Rewarded Licks'])
    non_rewarded = flatten_nested_times(row['Times Non Rewarded Licks'])
    for bout in np.unique(bouts):
        times = ts[bouts == bout]
        r = [t for t in rewarded if len(times) and times[0] <= t <= times[-1]]
        nr = [t for t in non_rewarded if len(times) and times[0] <= t <= times[-1]]
        rewards.append(len(r))
        failures.append(sum(t > max(r) for t in nr) if r else len(nr))
    return failures, rewards

class LoadingPerformanceTests(unittest.TestCase):
    def test_counts_match_original_with_unsorted_and_missing_events(self):
        rng = np.random.default_rng(44)
        for _ in range(60):
            n = int(rng.integers(0, 300))
            ts = rng.integers(0, 100, n).astype(float)
            bouts = rng.integers(0, 15, n).astype(float)
            if n:
                ts[rng.integers(n)] = np.nan
                bouts[rng.integers(n)] = np.nan
            row = {'Timestamps': ts, 'Bout for Timestamps': bouts,
                   'Times Rewarded Licks': [rng.integers(0, 100, 50), np.array([np.nan])],
                   'Times Non Rewarded Licks': [rng.integers(0, 100, 90), np.array([np.nan])]}
            expected = reference(row)
            self.assertEqual(compute_failures(row), expected[0])
            self.assertEqual(count_reward_per_bout(row), expected[1])

if __name__ == '__main__': unittest.main()
