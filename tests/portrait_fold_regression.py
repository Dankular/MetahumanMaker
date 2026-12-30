"""Synthetic oblique fold and counterexamples without image or rig files."""

import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_fold


class Fold(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.arange(-25.0, 26.0, 5.0), np.arange(-16.0, 17.0))
        p, q = x.ravel(), y.ravel()
        z = 50.0 + 1.8 * np.tanh(q / 2.5)
        xyz = np.column_stack([p * z / 400.0, q * z / 400.0, z])
        indices = [j * 11 + i for j in range(32) for i in range(10)]
        tri = [[i, i + 1, i + 11] for i in indices] + [[i + 1, i + 12, i + 11] for i in indices]
        self.problem = dict(
            camera=dict(
                role="oblique",
                at=[0.0, 0.0, 0.0],
                right=[1.0, 0.0, 0.0],
                down=[0.0, 1.0, 0.0],
                ahead=[0.0, 0.0, 1.0],
                focal=1024.0,
            ),
            posed=xyz,
            neutral=xyz.copy(),
            triangles=tri,
            weights=np.clip((p / 20.0)[:, None], 0.0, 1.0),
            fixed=[0],
            stations=[[i, 200.0, 204.0 if i > 200 else 200.0, 0.25] for i in (182.0, 192.0, 212.0, 218.0)],
            current=[[0.0, 0.0, 0.0]],
            prior=[[0.0, 0.0, 0.0]],
            mutable=[True],
        )

    def test_measured_geometry(self):
        result = portrait_fold.fit(**self.problem)
        self.assertEqual(result["drivers"], [2, 3])
        self.assertEqual(result["controls"], [0])
        self.assertGreater(min(result["gain_px"][2:]), 0.25)
        self.assertEqual(result["gain_px"][:2], [0.0, 0.0])
        self.assertTrue(all(v["passed"] for v in result["checks"].values()))

    def test_shadow_only(self):
        self.problem["posed"][:, 2] = 50.0
        with self.assertRaises(ValueError):
            portrait_fold.fit(**self.problem)

    def test_unsupported(self):
        for field, value in (("mutable", [False]), ("fixed", [10]), ("prior", [[0.2, 0.0, 0.0]])):
            with self.assertRaises(ValueError):
                portrait_fold.fit(**dict(self.problem, **{field: value}))

    def test_opposed_scans(self):
        self.problem["stations"][-1][2] = 195.0
        with self.assertRaises(ValueError):
            portrait_fold.fit(**self.problem)

    def test_misregistered_shadow(self):
        self.problem["stations"][-1][1] = 202.0
        with self.assertRaises(ValueError):
            portrait_fold.fit(**self.problem)


if __name__ == "__main__":
    unittest.main()
