import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.ephys_bridge import alignment_in_use
from backend.recordings_bridge import (
    FLAT_SKULL_PITCH_DEG, _decimate, _geometry, from_flat_skull, target_of, to_flat_skull,
)


class TargetRegionTests(unittest.TestCase):
    def test_layers_map_to_target_regions(self):
        # ALM = MOs within 1 mm of AP +2.5 / ML ±1.5 mm (horizontal plane), either hemisphere.
        self.assertEqual(target_of("MOs5", 2500, 1500), "ALM")
        self.assertEqual(target_of("MOs2/3", 2900, -1200), "ALM")
        self.assertIsNone(target_of("MOs5", 1000, 600))
        self.assertIsNone(target_of("MOs5"))
        self.assertIsNone(target_of("MOp5", 2500, 1500))
        self.assertEqual(target_of("CP"), "CP")
        self.assertEqual(target_of("ORBvl6a"), "ORB")
        self.assertIsNone(target_of("MOp6a"))
        self.assertIsNone(target_of("ACB"))
        self.assertIsNone(target_of(None))


class GeometryTests(unittest.TestCase):
    def test_vertical_probe_without_annotation(self):
        # Flat-skull (AP, DV, ML) µm: a vertical track 3 mm deep, 2 mm anterior and 1 mm right of bregma,
        # given to _geometry in native CCF.
        dv = np.linspace(1332.0, 4332.0, 50)
        flat = np.column_stack([np.full_like(dv, 3400.0), dv, np.full_like(dv, 6739.0)])
        geometry = _geometry(from_flat_skull(flat), None, {})
        self.assertAlmostEqual(geometry["depth_mm"], 3.0, places=2)
        self.assertAlmostEqual(geometry["theta_deg"], 0.0, places=1)
        self.assertAlmostEqual(geometry["entry"]["ap"], 2.0, places=3)
        self.assertAlmostEqual(geometry["entry"]["ml"], 1.0, places=3)
        self.assertAlmostEqual(geometry["tip"]["dv"], -4.0, places=3)

    def test_ccf_vertical_probe_is_tilted_in_flat_skull(self):
        # Vertical in the CCF (pitched 5° nose-down) = 5° from vertical in flat skull, tip towards anterior,
        # i.e. 180° from the bregma -> lambda axis.
        dv = np.linspace(1332.0, 4332.0, 50)
        points = np.column_stack([np.full_like(dv, 3400.0), dv, np.full_like(dv, 6739.0)])
        geometry = _geometry(points, None, {})
        self.assertAlmostEqual(geometry["theta_deg"], FLAT_SKULL_PITCH_DEG, places=1)
        self.assertAlmostEqual(abs(geometry["phi_deg"]), 180.0, places=1)


class AlignmentDeltaTests(unittest.TestCase):
    def test_pure_shift_gives_the_shift_whatever_the_track_length(self):
        from backend.recordings_bridge import alignment_delta_um, shift_manual_locations
        initial = _straight_probe(top_dv=-2500.0)  # track annotated well below the surface
        moved = {key: dict(value) for key, value in initial.items()}
        for key, value in moved.items():
            if key.startswith("channel_"):
                value["z"] += 150.0
        self.assertAlmostEqual(alignment_delta_um(initial, moved), 150.0, places=6)
        self.assertAlmostEqual(alignment_delta_um(initial, initial), 0.0, places=6)

    def test_stretch_gives_the_median_move(self):
        from backend.recordings_bridge import alignment_delta_um
        initial = _straight_probe()
        stretched = {key: dict(value) for key, value in initial.items()}
        for key, value in stretched.items():
            if key.startswith("channel_"):
                value["z"] = -4300.0 + (value["z"] + 4300.0) * 1.1  # tip fixed, track 10 % longer
        moves = [stretched[k]["z"] - initial[k]["z"] for k in initial if k.startswith("channel_")]
        self.assertAlmostEqual(alignment_delta_um(initial, stretched), float(np.median(moves)), places=6)


class FlatSkullTests(unittest.TestCase):
    def test_round_trip_and_bregma_fixed(self):
        points = np.array([[5400.0, 332.0, 5739.0], [3000.0, 2500.0, 4000.0], [9000.0, 6000.0, 7000.0]])
        np.testing.assert_allclose(from_flat_skull(to_flat_skull(points)), points, atol=1e-9)
        np.testing.assert_allclose(to_flat_skull(points[0]), points[0], atol=1e-9)

    def test_nose_up_lifts_anterior_points(self):
        # 4 mm anterior of bregma, same native DV: higher (smaller DV) in flat skull; ML unchanged.
        anterior = to_flat_skull(np.array([1400.0, 332.0, 6000.0]))
        self.assertAlmostEqual(anterior[1], 332.0 - 4000.0 * np.sin(np.radians(FLAT_SKULL_PITCH_DEG)), places=6)
        self.assertEqual(anterior[2], 6000.0)


class DecimateTests(unittest.TestCase):
    def test_merges_close_vertices_and_drops_collapsed_faces(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [500, 0, 0], [0, 500, 0]], dtype=float)
        faces = np.array([[0, 1, 2], [0, 3, 4]])
        merged, kept = _decimate(vertices, faces, 100.0)
        self.assertEqual(len(merged), 3)
        self.assertEqual(len(kept), 1)


if __name__ == "__main__":
    unittest.main()


class AlignmentChoiceTests(unittest.TestCase):
    def test_channel_table_follows_the_saved_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            manual = session / "alf" / "probe00" / "channel_locations.json"
            manual.parent.mkdir(parents=True)
            manual.write_text("{}")
            proposal = session / "auto_alignment" / "probe00"
            proposal.mkdir(parents=True)
            self.assertEqual(alignment_in_use(session, "probe00", manual), (manual, "manual"))
            (proposal / "alignment_choice.json").write_text(json.dumps({"choice": "auto"}))
            # Auto chosen but no proposal file: stay on the manual alignment.
            self.assertEqual(alignment_in_use(session, "probe00", manual), (manual, "manual"))
            (proposal / "channel_locations.proposed.json").write_text("{}")
            path, kind = alignment_in_use(session, "probe00", manual)
            self.assertEqual((path.name, kind), ("channel_locations.proposed.json", "auto"))
            (proposal / "alignment_choice.json").write_text(json.dumps({"choice": "manual"}))
            self.assertEqual(alignment_in_use(session, "probe00", manual), (manual, "manual"))
            # A shifted manual alignment is used once its channel table exists.
            (proposal / "alignment_choice.json").write_text(json.dumps({"choice": "manual", "manual_shift_um": 100}))
            self.assertEqual(alignment_in_use(session, "probe00", manual), (manual, "manual"))
            (proposal / "channel_locations.manual_shifted.json").write_text("{}")
            path, kind = alignment_in_use(session, "probe00", manual)
            self.assertEqual((path.name, kind), ("channel_locations.manual_shifted.json", "manual"))


ATLAS_DIR = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"


def _straight_probe(top_dv: float = -500.0, tip_dv: float = -4300.0) -> dict:
    """Vertical probe at AP -1 mm / ML +1.5 mm (IBL µm), channels every 20 µm from the tip."""
    locations = {"origin": {"bregma": [5739, 5400, 332]}}
    for channel, axial in enumerate(np.arange(0, 3840, 20.0)):
        dv = tip_dv + axial
        if dv > top_dv:
            break
        locations[f"channel_{channel}"] = {"x": 1500.0, "y": -1000.0, "z": float(dv), "axial": float(axial), "lateral": 0.0, "brain_region": "x"}
    return locations


@unittest.skipUnless((ATLAS_DIR / "annotation.tiff").is_file(), "Allen 25 µm atlas not installed")
class ManualShiftTests(unittest.TestCase):
    def test_shift_moves_every_channel_along_the_track_and_relabels_it(self):
        from backend.recordings_bridge import AllenAtlas, shift_manual_locations

        atlas = AllenAtlas(ATLAS_DIR)
        locations = _straight_probe()
        picks = np.array([[1500.0, -1000.0, 0.0], [1500.0, -1000.0, -4500.0]])
        same = shift_manual_locations(locations, 0, atlas.annotation_path, atlas, picks)
        up = shift_manual_locations(locations, 150, atlas.annotation_path, atlas, picks)
        for key in (key for key in locations if key.startswith("channel_")):
            self.assertAlmostEqual(up[key]["z"] - locations[key]["z"], 150.0, places=3)
            self.assertAlmostEqual(up[key]["x"], locations[key]["x"], places=3)
            self.assertEqual(up[key]["axial"], locations[key]["axial"])
        # Regions are read from the atlas: the shifted channel at depth d gets the region of depth d + 150 µm.
        # Channels are 20 µm apart: shifted by 160 µm, channel 0 sits where channel 8 was.
        up160 = shift_manual_locations(locations, 160, atlas.annotation_path, atlas, picks)
        self.assertEqual([up160[f"channel_{n}"]["brain_region"] for n in range(20)], [same[f"channel_{n + 8}"]["brain_region"] for n in range(20)])
        self.assertNotEqual({value["brain_region"] for key, value in same.items() if key.startswith("channel_")}, {"x"})

    def test_context_beyond_the_probe_matches_what_a_shift_brings_in(self):
        from backend.recordings_bridge import (AllenAtlas, _channel_table, _shank, shift_manual_locations,
                                               track_context, track_direction)

        atlas = AllenAtlas(ATLAS_DIR)
        locations = _straight_probe(top_dv=-1500.0)
        picks = np.array([[1500.0, -1000.0, 0.0], [1500.0, -1000.0, -4500.0]])
        shank = _shank(_channel_table(locations))
        depths, acronyms, _ = track_context(shank, track_direction(picks), atlas.annotation_path, atlas)
        context = dict(zip(np.round(depths, 1), acronyms))
        top, tip = shank["axial"].max(), shank["axial"].min()
        self.assertEqual((min(depths), max(depths)), (tip - 3000, top + 3000))
        # Shifted 200 µm up, the top channel sits where the context 200 µm above the top is (and the tip 200 µm below it).
        up = shift_manual_locations(locations, 200, atlas.annotation_path, atlas, picks)
        down = shift_manual_locations(locations, -200, atlas.annotation_path, atlas, picks)
        top_channel = next(key for key, value in locations.items() if key.startswith("channel_") and value["axial"] == top)
        self.assertEqual(up[top_channel]["brain_region"], context[round(top + 200, 1)])
        self.assertEqual(down["channel_0"]["brain_region"], context[round(tip - 200, 1)])

    def test_service_saves_the_shift_and_the_shifted_table(self):
        import pandas as pd
        from backend.recordings_bridge import RecordingsService

        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "M1" / "2026_01_01"
            manual = session / "alf" / "probe00" / "channel_locations.json"
            manual.parent.mkdir(parents=True)
            manual.write_text(json.dumps(_straight_probe()))
            (manual.parent / "xyz_picks.json").write_text(json.dumps({"xyz_picks": [[1500, -1000, 0], [1500, -1000, -4500]]}))
            index = pd.DataFrame([{"mouse": "M1", "date": "2026-01-01", "probe": "probe00", "session_dir": str(session)}])
            service = RecordingsService(Path(directory), ATLAS_DIR, lambda: index)
            service.set_alignment_choice("M1", "2026-01-01", "probe00", "manual", "tester", 100)
            folder = session / "auto_alignment" / "probe00"
            saved = json.loads((folder / "alignment_choice.json").read_text())
            self.assertEqual((saved["choice"], saved["manual_shift_um"], saved["decided_by"]), ("manual", 100, "tester"))
            shifted = json.loads((folder / "channel_locations.manual_shifted.json").read_text())
            self.assertAlmostEqual(shifted["channel_0"]["z"], _straight_probe()["channel_0"]["z"] + 100, places=3)
            self.assertEqual(alignment_in_use(session, "probe00", manual)[0].name, "channel_locations.manual_shifted.json")
            # Not a multiple of 50 µm: refused, nothing changed.
            with self.assertRaises(ValueError):
                service.set_alignment_choice("M1", "2026-01-01", "probe00", "manual", "tester", 120)
            # Back to 0: the shifted table is removed and the manual alignment is used again.
            service.set_alignment_choice("M1", "2026-01-01", "probe00", "manual", "tester", 0)
            self.assertFalse((folder / "channel_locations.manual_shifted.json").exists())
            self.assertEqual(alignment_in_use(session, "probe00", manual), (manual, "manual"))

    def test_confidence_is_saved_with_the_choice_and_survives_it(self):
        import pandas as pd
        from backend.ephys_bridge import read_alignment_choice
        from backend.recordings_bridge import RecordingsService

        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "M1" / "2026_01_01"
            (session / "alf" / "probe00").mkdir(parents=True)
            index = pd.DataFrame([{"mouse": "M1", "date": "2026-01-01", "probe": "probe00", "session_dir": str(session)}])
            service = RecordingsService(Path(directory), ATLAS_DIR, lambda: index)
            # A confidence alone, before any manual / auto choice: no choice is invented.
            service.set_alignment_confidence("M1", "2026-01-01", "probe00", "medium", "  decoders disagree at the tip ", "tester")
            saved = read_alignment_choice(session, "probe00")
            self.assertEqual((saved["confidence"], saved["confidence_note"], saved["confidence_by"]), ("medium", "decoders disagree at the tip", "tester"))
            self.assertNotIn("choice", saved)
            # Choosing the alignment keeps the confidence, and rating again keeps the choice.
            service.set_alignment_choice("M1", "2026-01-01", "probe00", "manual", "tester", 0)
            self.assertEqual(read_alignment_choice(session, "probe00")["confidence"], "medium")
            service.set_alignment_confidence("M1", "2026-01-01", "probe00", "high", None, "tester")
            saved = read_alignment_choice(session, "probe00")
            self.assertEqual((saved["choice"], saved["confidence"], saved["confidence_note"]), ("manual", "high", ""))
            with self.assertRaises(ValueError):
                service.set_alignment_confidence("M1", "2026-01-01", "probe00", "excellent", None, "tester")
            # Cleared: the choice stays, the confidence keys go.
            service.set_alignment_confidence("M1", "2026-01-01", "probe00", None, None, "tester")
            saved = read_alignment_choice(session, "probe00")
            self.assertEqual(saved["choice"], "manual")
            self.assertFalse(any(key.startswith("confidence") for key in saved))
