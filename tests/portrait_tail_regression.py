"""Synthetic camera and groom checks without any recorded portraits."""

import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_tail as tail


class TestTail(unittest.TestCase):
    def setUp(self):
        self.camera = dict(at=[0, 0, 0], right=[1, 0, 0], down=[0, 1, 0], ahead=[0, 0, 1], focal=1000.0)
        self.anchors = [
            dict(
                id=i,
                outer=np.array([512.0, 512.0]),
                optical=np.array([[100.0, 0], [0.0, -1.0]]),
                heights=dict(outer=80.0, crest=84.0),
            )
            for i in ("control", "repeat")
        ]
        self.data = dict(
            outer=[80.0, 80.0, 81.0, 81.0, 80.0],
            crest=[84.0, 84.0, 85.0, 85.0, 84.0],
            inner=[83.0, 83.0, 83.0, 83.0, 83.0],
        )
        self.target = [86.0, 90.0]
        self.hair = np.array(
            [[[1.0, -8.0, 100.0], [0.9, -8.0, 99.9]], [[3.8, -8.4, 100.0], [3.7, -8.4, 99.9]]]
        )

    def request(self):
        return tail.roots(
            hair=self.hair,
            sides=["L", "R"],
            side="R",
            anchors=self.anchors,
            camera=self.camera,
            target=self.target,
        )

    def test_side_and_duplicate(self):
        self.assertEqual(self.request()["ids"].tolist(), [1])
        self.anchors[0]["id"] = "repeat"
        with self.assertRaises(ValueError):
            self.request()

    def test_high_tail_is_not_raised(self):
        self.target[0] = 78.0
        self.assertEqual(self.request()["status"], "held")

    def test_preserve_taper_and_length(self):
        p = self.request()
        n = np.array([[0.0, 0.0, -1.0]])
        root = p["rays"] * 100.0
        kw = dict(hair=self.hair[1:], original=n, normals=n, camera=self.camera, anchors=self.anchors)
        c = tail.comb(p, roots_cm=root, **kw)
        np.testing.assert_allclose(c["points"][:, 0], root)
        self.assertAlmostEqual(np.linalg.norm(np.diff(c["points"], axis=1)), np.sqrt(0.02))
        self.assertTrue(c["blocked"][0])  # requested root is over 5 mm away
        with self.assertRaises(ValueError):
            tail.comb(p, roots_cm=root + 0.01, **kw)
        # An admissible root stays admissible regardless of the last orientation sampled.
        close = self.hair[1:] - self.hair[1:, :1] + root[:, None]
        close[0, 1, 1] += 3.0
        near = tail.comb(p, roots_cm=root, **dict(kw, hair=close))
        self.assertFalse(near["invalid"][0])
        self.assertTrue(c["invalid"][0])

    def test_inner_motion_and_missing(self):
        self.assertTrue(tail.evaluate(self.target, [self.data, self.data])["passed"])
        for key, value in (("inner", 83.3), ("crest", None), ("outer", 89.0)):
            other = {k: v.copy() for k, v in self.data.items()}
            other[key][2] = value
            self.assertFalse(tail.evaluate(self.target, [self.data, other])["passed"])

    def test_release(self):
        self.data["crest"][-1] = 84.3
        self.assertFalse(tail.evaluate(self.target, [self.data, self.data])["passed"])

    def test_direct_visibility_oblique_and_occluded(self):
        test = dict(points=self.hair, invalid=np.zeros(2, bool), blocked=np.array([True, False]))
        self.assertEqual(tail.occluded(test, self.hair).tolist(), [True, False])
        depth = np.array([[0.0, 0.1], [0.0, -0.1]])
        self.assertEqual(tail.occluded(test, self.hair, depth).tolist(), [False, True])
        test["invalid"][0] = True
        self.assertEqual(tail.occluded(test, self.hair, depth).tolist(), [True, True])
        test["invalid"][0] = False
        depth[0, 0] = 0.01
        self.assertEqual(tail.occluded(test, self.hair, depth).tolist(), [True, True])
        with self.assertRaises(ValueError):
            tail.occluded(test, self.hair, depth[:, :1])
        with self.assertRaises(ValueError):
            tail.occluded(test, self.hair + 0.01, depth)


if __name__ == "__main__":
    unittest.main()
