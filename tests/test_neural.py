import unittest

import numpy as np
import pandas as pd

from backend import neural


class RegionGroupTests(unittest.TestCase):
    def test_layers_are_dropped_from_cortical_areas_only(self):
        self.assertEqual(neural.region_group("ORBl5"), "ORBl")
        self.assertEqual(neural.region_group("MOs2/3"), "MOs")
        self.assertEqual(neural.region_group("ORBvl6a"), "ORBvl")
        self.assertEqual(neural.region_group("SSp-ul4"), "SSp-ul")
        self.assertEqual(neural.region_group("CA1"), "CA1")
        self.assertEqual(neural.region_group("CP"), "CP")


def _objects(items):
    """1-D object array of arrays (np.array would stack equal-length arrays into 2-D)."""
    out = np.empty(len(items), dtype=object)
    out[:] = items
    return out


class BoutEventTests(unittest.TestCase):
    def test_events_and_outcomes_per_bout(self):
        row = {
            "Time First Lick": np.array([np.nan, 22.0, np.nan]),
            "Traveling Epochs": _objects([np.array([0.0, 20.0]), np.array([30.0, 40.0])]),
            "Times Rewarded Licks": _objects([np.array([]), np.array([23.5, 22.5]), np.array([])]),
            "Correct Bouts": np.array([False, True, False]),
            "Error Bouts": np.array([False, False, False]),
            "Missed Bouts": np.array([False, False, True]),
        }
        events = neural.bout_events(row)
        self.assertEqual(events["outcome"].tolist(), ["Unclassified", "Correct", "Missed"])
        np.testing.assert_array_equal(events["arrival"], [np.nan, 20.0, 40.0])
        np.testing.assert_array_equal(events["first_reward"], [np.nan, 22.5, np.nan])
        # Travel 1 starts when the mouse leaves bout 1; bout 0 is the session start.
        np.testing.assert_array_equal(events["leave"], [np.nan, 30.0, np.nan])


class SpikeTests(unittest.TestCase):
    def test_group_spikes_moves_to_the_behavior_clock_and_splits_by_unit(self):
        times, offsets = neural.group_spikes(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 0, 1, 5]), 2, a=2.0, b=1.0)
        np.testing.assert_array_equal(offsets, [0, 1, 3])
        np.testing.assert_array_equal(times[offsets[0]:offsets[1]], [5.0])
        np.testing.assert_array_equal(times[offsets[1]:offsets[2]], [3.0, 7.0])

    def test_trial_counts_and_autocorrelogram(self):
        spikes = np.array([9.95, 10.02, 10.04, 10.5, 20.01])
        counts = neural.trial_counts(spikes, np.array([10.0, 20.0]), np.array([-0.1, 0.0, 0.1]))
        np.testing.assert_array_equal(counts, [[1, 2], [0, 1]])
        lags, acg = neural.autocorrelogram(np.array([0.0, 0.010, 0.0205]), half_ms=15, bin_ms=1)
        self.assertEqual(acg.sum(), 4)  # ±10 ms twice, ±10.5 ms twice; the 20.5 ms pair is out of range
        self.assertEqual(acg[np.argmin(np.abs(lags - 10.5))], 2)


def _probe(rates_after: dict[str, float]) -> neural.ProbeSpikes:
    """Two good units in MOs5 and one in CP; unit 0 fires after correct arrivals only."""
    rng = np.random.default_rng(0)
    arrivals = np.arange(20.0, 400.0, 20.0)
    outcomes = np.array(["Correct", "Error", "Missed"] * 7)[:len(arrivals)]
    spikes = {unit: np.sort(rng.uniform(0, 420, 900)) for unit in range(3)}
    burst = [np.linspace(t + 0.1, t + 1.0, int(rates_after[o])) for t, o in zip(arrivals, outcomes)]
    spikes[0] = np.sort(np.r_[spikes[0], np.concatenate(burst)])
    labels = np.concatenate([np.full(len(value), unit) for unit, value in spikes.items()])
    times, offsets = neural.group_spikes(np.concatenate(list(spikes.values())), labels, 3)
    units = pd.DataFrame({"unit_id": [0, 1, 2], "bombcell_label": "good", "depth_um": [100.0, 200.0, 300.0],
                          "brain_region": ["MOs5", "MOs5", "CP"], "peak_channel": [1, 2, 3]})
    events = pd.DataFrame({"bout": np.arange(len(arrivals)), "outcome": outcomes, "arrival": arrivals,
                           "first_lick": np.nan, "first_reward": np.nan, "leave": arrivals + 8})
    return neural.ProbeSpikes(units=units, times=times, offsets=offsets, events=events, start_s=0.0, stop_s=420.0)


class PopulationTests(unittest.TestCase):
    def test_response_by_outcome_and_regions(self):
        result = neural.population(_probe({"Correct": 30, "Error": 0, "Missed": 0}), "arrival")
        self.assertEqual(result["trials"], {"Correct": 7, "Error": 6, "Missed": 6})
        after = (result["time_s"] > 0.2) & (result["time_s"] < 0.9)
        self.assertGreater(result["z_by"]["Correct"][0, after].mean(), 3)
        self.assertLess(abs(result["z_by"]["Error"][0, after].mean()), 1.5)
        # Regions need MIN_REGION_UNITS (3) good units: MOs (2) and CP (1) are left out of the grid.
        self.assertEqual([item["region"] for item in result["regions"]], [])
        figures = neural.population_figures(result)
        self.assertIsNone(figures["regions_figure"])
        self.assertIsNotNone(figures["units_figure"])

    def test_unit_table_lists_only_units_with_spikes(self):
        data = _probe({"Correct": 30, "Error": 0, "Missed": 0})
        data.units = pd.concat([data.units, pd.DataFrame({"unit_id": [3], "bombcell_label": ["mua"], "depth_um": [50.0],
                                                           "brain_region": ["CP"], "peak_channel": [4]})], ignore_index=True)
        data.offsets = np.r_[data.offsets, data.offsets[-1]]  # unit 3: no spike in the spikepack
        self.assertEqual([row["unit_id"] for row in neural.unit_table(data)], [0, 1, 2])

    def test_unit_figures(self):
        data = _probe({"Correct": 30, "Error": 5, "Missed": 0})
        figures = neural.unit_figures(data, 0, "arrival")
        self.assertEqual(figures["trials"], 13)  # valid bouts only: 7 correct + 6 error
        self.assertIsNone(figures["waveform_figure"])
        with self.assertRaises(LookupError):
            neural.unit_figures(data, 9, "arrival")
        with self.assertRaises(ValueError):
            neural.unit_figures(data, 0, "nope")


if __name__ == "__main__":
    unittest.main()
