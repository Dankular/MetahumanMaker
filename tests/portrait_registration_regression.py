"""Numerical ray transfer, occlusion and independent detector drift tests."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_registration as registration


CAMERA = dict(
    at=[0.0, 0.0, 0.0], right=[1.0, 0.0, 0.0], down=[0.0, 1.0, 0.0], ahead=[0.0, 0.0, 1.0], focal=800.0
)


class Registration(unittest.TestCase):
    def test_ray(self):
        alt = dict(
            CAMERA, right=[0.8, 0.0, -0.6], ahead=[0.6, 0.0, 0.8], focal=1200.0, principal=[380.0, 540.0]
        )
        a = np.array([[730.0, 512.0], [412.0, 309.0]])
        b = registration.transfer(a, CAMERA, alt)
        np.testing.assert_allclose(registration.transfer(b, alt, CAMERA), a)
        np.testing.assert_allclose(registration.transfer([[512.0, 512.0]], CAMERA, alt), [[-520.0, 540.0]])
        with self.assertRaises(ValueError):
            registration.transfer(a, CAMERA, dict(alt, at=[0.0, 0.0, 1.0]))
        with self.assertRaises(ValueError):
            registration.transfer(a, CAMERA, dict(alt, focal=float("nan")))

    def test_surface(self):
        if not __import__("importlib").util.find_spec("igl"):
            self.skipTest("libigl unavailable")
        base = np.array([[-1, -1, 10], [0, 1, 10], [1, -1, 10], [3, -1, 4], [4, 1, 4], [5, -1, 4]], float)
        view = dict(camera=CAMERA, xyz=base)
        data = dict(camera=dict(CAMERA, at=[0.25, 0.0, 0.0]), xyz=base.copy())
        data["xyz"][:3, 0] += 0.5
        triangles = [[0, 1, 2], [3, 4, 5]]
        src = {"inside": [512, 512], "outside": [22, 22]}
        result = registration.surface_transfer(src, view, data, triangles)
        self.assertFalse(result["outside"]["observed"])
        np.testing.assert_allclose(result["inside"]["point"], [532.0, 512.0])
        data["xyz"][3:, 0] -= 3.65
        result = registration.surface_transfer(src, view, data, triangles)
        self.assertEqual(result["inside"]["reason"], "occluded")

    def test_drift(self):
        pixels = np.random.default_rng(16).integers(0, 255, (1024, 1024), dtype=np.uint8)

        def capture(n, x, motion=0):
            return dict(camera=CAMERA, id=n, points={"tip": [x, 500.0]}, grey=np.roll(pixels, motion, 1))

        control = [capture(i, 500.0) for i in range(2)]
        drift = [capture(i + 2, 504.0) for i in range(2)]
        moved = [capture(i + 2, 504.0, 4) for i in range(2)]
        target = {"tip": [505.0, 500.0]}

        def evaluate(candidate, visible=True):
            return registration.evaluate(control, candidate, target, visible={"tip": visible})["tip"]

        row = evaluate(drift)
        self.assertEqual(row["status"], "conflict")
        self.assertGreater(min(row["anchors"][0]["drift_px"]), 3.9)
        self.assertEqual(evaluate(moved)["status"], "improved")
        self.assertEqual(evaluate(moved, False)["status"], "unobserved")
        with self.assertRaises(ValueError):
            evaluate([moved[0]] * 2)
        with self.assertRaises(ValueError):
            evaluate([moved[0], dict(moved[1], camera=dict(CAMERA, focal=1010.0))])


if __name__ == "__main__":
    unittest.main()
