"""A sloped, three-joint contour with an untouched inner control and weld."""

import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_contact


class Contact(unittest.TestCase):
    def setUp(self):
        points = np.array([[x - 0.5 * y, y, 20.0] for x in range(3) for y in range(4)], float)
        tri = np.array([v for i in [0, 1, 2, 4, 5, 6] for v in [(i, i + 4, i + 1), (i + 1, i + 4, i + 5)]])
        self.problem = dict(
            camera=dict(
                role="profile",
                at=[0.0, 0.0, 0.0],
                right=[1.0, 0.0, 0.0],
                down=[0.0, 1.0, 0.0],
                ahead=[0.0, 0.0, 1.0],
                focal=1024.0,
            ),
            posed=points,
            neutral=points.copy(),
            triangles=tri,
            weights=np.repeat(np.eye(3), 4, axis=0),
            current=np.zeros((3, 3)),
            proposed=np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.07, 0.0, 0.0]]),
            fixed=[0],
            station=dict(edge=[8, 9], material_fraction=0.5, error_px=-4.0),
        )

    def test_only_contact_turns(self):
        result = portrait_contact.reorient(**self.problem)
        self.assertEqual(result["controls"], [2])
        self.assertEqual(result["offsets"][:2], self.problem["proposed"][:2].tolist())
        np.testing.assert_allclose(result["offsets"][2], [0.07 / np.sqrt(1.25), 0.035 / np.sqrt(1.25), 0.0])
        self.assertTrue(all(v["passed"] for v in result["checks"].values()))

    def test_fixed_or_unrelated_contact(self):
        for key, value in (
            ("fixed", [8]),
            ("station", dict(self.problem["station"], edge=[4, 10])),
            ("station", dict(self.problem["station"], error_px=3.0)),
        ):
            with self.assertRaises(ValueError):
                portrait_contact.reorient(**dict(self.problem, **{key: value}))

    def test_release_also_protected(self):
        self.problem["neutral"][8] = self.problem["neutral"][4] + [0.001, 0.0, 0.0]
        with self.assertRaises(ValueError):
            portrait_contact.reorient(**self.problem)


if __name__ == "__main__":
    unittest.main()
