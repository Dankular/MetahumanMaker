"""Tests for a pose-constrained local jaw patch on synthetic geometry."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_profile_shape as jaw


class ShapeChecks(unittest.TestCase):
    def setUp(self):
        n = 7
        self.xyz = np.array([(j - 3, i - 3, 10.0) for i in range(n) for j in range(n)])
        faces = []
        for i in range(n - 1):
            for j in range(n - 1):
                k = i * n + j
                faces.extend([[k, k + 1, k + n], [k + n, k + 1, k + n + 1]])
        self.tri = np.array(faces)
        self.fixed = np.flatnonzero(np.max(abs(self.xyz[:, :2]), axis=1) == 3.0)
        self.views = {}
        for role in ("primary", "support", "profile", "oblique"):
            camera = dict(
                role=role,
                at=[0.0, 0.0, 0.0],
                right=[1.0, 0.0, 0.0],
                down=[0.0, 1.0, 0.0],
                ahead=[0.0, 0.0, 1.0],
                focal=400.0,
            )
            if role == "profile":
                camera.update(at=[-10.0, 0.0, 9.0], right=[0.0, 0.0, -1.0], ahead=[1.0, 0.0, 0.0])
            self.views[role] = dict(
                camera=camera, xyz=self.xyz, linear=np.tile(np.eye(3), (len(self.xyz), 1, 1))
            )
        self.targets = [
            dict(edge=(k, k + 7), material_fraction=0.5, error_px=-2.0, ray=[1.0, 0.0])
            for k in (10, 17, 24)
        ]

    def solve(self):
        return jaw.solve(self.xyz, self.tri, self.fixed, self.views, self.targets, width=440.0)

    def test_primary_rays_and_silhouettes(self):
        candidate = self.solve()
        self.assertFalse(np.any(candidate[self.fixed]))
        checks = jaw.verify(self.xyz, self.tri, candidate, self.fixed, self.views)
        self.assertLess(checks["primary"]["surface_px"], 1e-8)
        self.assertGreater(checks["profile"]["surface_px"], 0.5)
        for k in ("primary", "support", "oblique"):
            self.assertEqual(checks[k]["contour_px"], 0.0)

    def test_missing_camera_rejected(self):
        del self.views["support"]
        with self.assertRaises(ValueError):
            self.solve()

    def test_changed_neck_rejected(self):
        trial = self.solve()
        trial[self.fixed[1], 0] = 0.0001
        with self.assertRaises(ValueError):
            jaw.verify(self.xyz, self.tri, trial, self.fixed, self.views)

    def test_false_profile_transfer_rejected(self):
        trial = self.solve()
        trial[17, 1] = 0.01
        with self.assertRaises(ValueError):
            jaw.verify(self.xyz, self.tri, trial, self.fixed, self.views)

    def test_unreliable_driver_rejected(self):
        self.targets[1]["error_px"] = 0.1
        with self.assertRaises(ValueError):
            self.solve()


if __name__ == "__main__":
    unittest.main()
