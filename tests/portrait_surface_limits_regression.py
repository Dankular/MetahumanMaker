"""Synthetic skin hierarchy and exact projected profile reach tests."""

import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_surface_limits as limits
import portrait_profile_shape_regression as fixtures


class JointTests(unittest.TestCase):
    def test_inactive_and_active_near_origin(self):
        names = ["base", "jaw", "chin", "unused", "tooth", "distant"]
        xyz = np.zeros((6, 3))
        xyz[[0, 2, 5], 2] = 155.0
        skin = csr_matrix(([1.0, 0.2, 0.8], ([0, 1, 1], [2, 2, 4])), shape=(2, 6))
        entries = limits.joint_roles(names, [0, 0, 1, 1, 1, 0], xyz, skin)
        self.assertEqual(entries["jaw"]["role"], "ancestor")
        self.assertTrue(entries["jaw"]["can_move_skin"])
        self.assertEqual(entries["chin"]["vertices"], 2)
        self.assertEqual(entries["tooth"]["role"], "weighted")
        self.assertEqual(entries["unused"]["role"], "placeholder")
        self.assertFalse(entries["unused"]["can_move_skin"])
        self.assertEqual(entries["distant"]["role"], "unweighted")

    def test_incomplete_or_cyclic_registration(self):
        for parents in ([1, 0], [0, 2], [0]):
            with self.assertRaises(ValueError):
                limits.joint_roles(["a", "b"], parents, np.zeros((2, 3)), [[1.0, 0.0]])


class ReachTests(unittest.TestCase):
    def setUp(self):
        self.grid = fixtures.ShapeChecks()
        self.grid.setUp()
        self.grid.views["profile"]["camera"]["at"] = [-10.0, 0.0, 9.95]
        self.grid.views["support"]["camera"]["at"] = [-4.0, 0.1, 2.0]
        self.sample = {"station": dict(y_px=512.0, reference_px=670.0)}

    def bound(self, budget=5.0, **kwargs):
        return limits.swept_profile(
            self.grid.tri,
            self.grid.fixed,
            self.grid.views,
            self.sample,
            width=1024.0,
            maximum_cm=0.31,
            support_px=budget,
            **kwargs,
        )["stations"]["station"]

    def test_budget_and_actual_solution(self):
        q = self.bound()
        self.assertGreater(q["maximum_gain_px"], 0.0)
        self.assertGreater(q["minimum_residual_px"], 0.0)
        self.assertLess(self.bound(0.2)["maximum_gain_px"], q["maximum_gain_px"])
        move = self.grid.solve()
        view = self.grid.views["profile"]
        p = view["xyz"] + limits.shape._effect(view, move)
        projected = limits.shape.fit.project(p, view["camera"])[self.grid.tri]
        x = limits._at_row(projected, 512.0, 1)
        self.assertGreater(x, q["current_px"])
        self.assertLessEqual(x, q["bound_px"] + 1.0e-7)

    def test_image_mirror(self):
        original = self.bound()
        self.grid.views["profile"]["camera"]["right"] = [0.0, 0.0, 1.0]
        self.sample["station"]["reference_px"] = 1024.0 - 670.0
        mirrored = self.bound(side="left")
        self.assertAlmostEqual(mirrored["maximum_gain_px"], original["maximum_gain_px"])
        self.assertAlmostEqual(mirrored["bound_px"] + original["bound_px"], 1024.0)

    def test_station_outside_or_wrong_direction(self):
        for y, x in ((512.0, 50.0), (0.0, 512.0), (-1.0, 210.0), (512.0, float("nan"))):
            self.sample = {"station": dict(y_px=y, reference_px=x)}
            with self.assertRaises(ValueError):
                self.bound()

    def test_fully_locked(self):
        self.grid.fixed = np.arange(len(self.grid.xyz))
        self.assertEqual(self.bound()["maximum_gain_px"], 0.0)


if __name__ == "__main__":
    unittest.main()
