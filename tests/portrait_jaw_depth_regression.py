"""Synthetic jaw offsets with explicit protected stations."""

import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_jaw_depth as jaw


class Depth(unittest.TestCase):
    def setUp(self):
        cam = dict(
            role="profile",
            at=[0.0, 0.0, 0.0],
            right=[1.0, 0.0, 0.0],
            down=[0.0, 1.0, 0.0],
            ahead=[0.0, 0.0, 1.0],
            focal=1024.0,
        )
        points = np.array([[x, y, 20.0] for x in range(3) for y in range(4)], float)
        tri = np.array([v for i in [0, 1, 2, 4, 5, 6] for v in [(i, i + 4, i + 1), (i + 1, i + 4, i + 5)]])
        w = np.array([[x / 2.0, 1.0 - x / 2.0] for x, y, z in points])
        drivers = [dict(edge=[i, i + 1], material_fraction=0.5, error_px=-6.0) for i in (8, 9, 10)]
        self.problem = dict(
            camera=cam,
            width=440.0,
            posed=points,
            neutral=points.copy(),
            triangles=tri,
            weights=w,
            current=np.array([[0.23, 0, 0], [0.01, 0, 0]]),
            fixed=[0],
            drivers=drivers,
            protect=[dict(edge=[0, 1], material_fraction=0.5, limit_px=0.0)],
            mutable=[True, False],
        )

    def test_existing_controls(self):
        result = jaw.fit(**self.problem)
        self.assertGreater(min(result["gains"]), 3.0)
        self.assertLessEqual(result["maximum_step_mm"], 2.4)
        self.assertLessEqual(result["offsets"][0][0], 0.45)
        self.assertEqual(result["offsets"][1], [0.01, 0.0, 0.0])
        self.assertTrue(all(v["passed"] for v in result["checks"].values()))

    def test_missing_support(self):
        for key, value in (("mutable", [False, False]), ("fixed", [10]), ("drivers", [])):
            with self.assertRaises(ValueError):
                jaw.fit(**dict(self.problem, **{key: value}))

    def test_conflicting_reference(self):
        self.problem["drivers"][1]["error_px"] = +4.0
        with self.assertRaises(ValueError):
            jaw.fit(**self.problem)

    def test_protected_shift(self):
        self.problem["protect"][0]["edge"] = [8, 9]
        with self.assertRaises(ValueError):
            jaw.fit(**self.problem)


if __name__ == "__main__":
    unittest.main()
