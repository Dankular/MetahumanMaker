"""Synthetic tests for the portable contact field, windows and strand integration."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_local_trials as trials


class LocalChecks(unittest.TestCase):
    def test_conflicting_windows_veto_bridge(self):
        rows = trials.windows(
            {"length": [0.0] * 9}, {"length": [-1.0] * 8 + [0.1]}, projected={"length": 0.2}
        )
        check = rows["length"]
        self.assertEqual((check["pairs"], check["above"], check["below"]), (81, 9, 72))
        self.assertIsNone(check["change_interval"])
        self.assertFalse(check["improves_all"])

    def test_single_corner_disagreement_blocks_registration(self):
        errors = {"head": [-5.0, -4.0], "wide": [-4.0, -5.0]}
        shift = {"head": [2.3, 2.4], "wide": [2.5, 2.0]}
        noise = {"head": 1.0, "wide": 1.0}
        self.assertFalse(trials.lift_supported(errors, shift, noise)["eligible_for_native"])
        shift["wide"][1] = 2.2
        self.assertTrue(trials.lift_supported(errors, shift, noise)["eligible_for_native"])

    def test_footprint_and_root(self):
        points = np.zeros((3, 7, 3))
        points[:, :, 1] = np.arange(7)
        upper, mid, end = np.zeros((3, 3, 7), bool)
        upper[0, 2] = mid[0, 4] = end[0, 6] = True
        rgb, stats = trials.strand_tint(points, [1, 1, 2], upper, mid, end, [0.4, 0.3, 0.2], group=1)
        self.assertEqual(stats["curves"], 1)
        self.assertFalse(rgb[1:].any() or rgb[upper].any() or rgb[:, 0].any())
        np.testing.assert_allclose(rgb[0, -1], [0.4, 0.3, 0.2])
        upper[0, 5] = True
        with self.assertRaises(ValueError):
            trials.strand_tint(points, [1, 1, 2], upper, mid, end, [0.4, 0.3, 0.2], group=1)

    def test_lower_edge_requires_both_flanks(self):
        image = np.full((70, 2), 150.0)
        image[20:40, 1] = 30.0
        report = trials.lower_edge(image, {"center": 0, "side": 1})
        self.assertIsNone(report["center"]["y"])
        self.assertIsNone(report["side"]["drop"])

    def test_independent_contacts(self):
        ids = np.tile(np.array([[0, 1, 2], [3, 4, 5]]), (40, 1, 1))
        bary = np.ones_like(ids) / 3
        args = dict(
            tip=0,
            upper=[0, 1, 2],
            lower=[0, 4, 5],
            locked=np.zeros(6, bool),
            contacts=(ids, bary),
            withheld=(ids.copy(), bary.copy()),
        )
        with self.assertRaisesRegex(ValueError, "Holdouts"):
            trials.corner(
                np.zeros((6, 3)), np.tile(np.eye(3), (6, 1, 1)), np.zeros((6, 3)), ids[0], **args
            )

    def test_closed_contacts_and_slide(self):
        # A matched rest pair with tangential motion preserves its vertical contact.
        ids = np.tile(np.array([[0, 1, 2], [3, 4, 5]]), (40, 1, 1))
        bary = np.ones_like(ids) / 3
        initial = np.array([[0.0, 0.0, 1.0], [1, 0, 1], [0, 1, 1], [0, 0, 1], [1, 0, 1], [0, 1, 1]])
        after = initial.copy()
        after[:, 2] += 0.06
        np.testing.assert_allclose(trials._gap(after, (ids, bary)), trials._gap(initial, (ids, bary)))
        after[0, 2] += 0.01
        self.assertTrue((trials._gap(after, (ids, bary)) > 0.0).all())


if __name__ == "__main__":
    unittest.main()
