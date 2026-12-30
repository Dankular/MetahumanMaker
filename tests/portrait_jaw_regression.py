"""Synthetic jaw tests. No editor, model files or head imagery are required."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_jaw as jaw


class JawChecks(unittest.TestCase):
    def setUp(self):
        self.camera = dict(
            role="profile",
            right=[1.0, 0.0, 0.0],
            down=[0.0, 1.0, 0.0],
            ahead=[0.0, 0.0, 1.0],
            focal=500.0,
            at=[0.0, 0.0, 0.0],
        )
        self.tri = np.array([[0, 1, 2], [1, 3, 2]])
        self.xyz = np.array(
            [[2.0, 0.0, 19.0], [2.0, 1.0, 20.0], [0.0, 0.0, 19.0], [0.0, 1.0, 20.0]]
        )
        self.stations = [
            dict(
                edge=[0, 1],
                fraction=0.1,
                ray=[1.0, 0.0],
                zone="chin",
                target=True,
                error_px=-2.0,
            ),
            dict(
                edge=[0, 1],
                fraction=0.9,
                ray=[1.0, 0.0],
                zone="chin",
                target=True,
                error_px=-3.0,
            ),
            dict(
                edge=[2, 3],
                fraction=0.5,
                ray=[1.0, 0.0],
                zone="fold",
                target=False,
                error_px=0.0,
            ),
        ]
        self.prior = {"prior": [0.02, 0.0, 0.0]}
        self.controls = {"prior": [0.0, 0.0, 1.0, 1.0], "chin": [1.0, 1.0, 0.0, 0.0]}
        self.shots = [
            dict(id=str(n), camera=self.camera, light="A", pose="B", quality="C")
            for n in range(4)
        ]
        self.native = {
            "chin": dict(
                reference=10.0,
                control=8.0,
                repeat=8.0,
                candidate=9.0,
                again=9.0,
                target=True,
                floor=0.25,
            ),
            "throat": dict(
                reference=13.0,
                control=12.0,
                repeat=12.0,
                candidate=12.0,
                again=12.0,
                target=False,
                floor=0.25,
            ),
        }

    def solve(self):
        return jaw.correction(
            self.xyz,
            self.tri,
            self.camera,
            440.0,
            self.controls,
            self.prior,
            self.stations,
            fixed_vertices=[2, 3],
        )

    def test_depth_correct_shift_preserves_prior_and_scanlines(self):
        row = self.solve()
        self.assertEqual(row["status"], "projected")
        self.assertFalse(row["native_verified"])
        self.assertEqual(row["replacement"]["prior"], self.prior["prior"])
        after = self.xyz.copy()
        after[:2] += row["replacement"]["chin"]
        uv = [
            jaw.fit.project(v, self.camera) * 440.0 / 1024.0 for v in (self.xyz, after)
        ]
        self.assertTrue(np.array_equal(uv[0][:, 1], uv[1][:, 1]))
        self.assertTrue(np.array_equal(uv[0][2:], uv[1][2:]))
        self.assertTrue(
            np.allclose(
                [0.9, 0.1] @ (uv[1][:2] - uv[0][:2]), [row["predicted_gain_px"][0], 0.0]
            )
        )
        self.assertLessEqual(row["predicted_gain_px"][0], 2.00001)

    def test_an_opposite_station_holds_entire_proposal(self):
        self.stations[1]["error_px"] = 1.0
        self.assertEqual(self.solve()["status"], "hold")

    def test_neck_weight_freezes_support(self):
        self.controls["prior"][2] = 0.8
        self.controls["chin"][2] = 0.2
        self.assertEqual(self.solve()["status"], "hold")

    def test_shadow_never_drives_geometry(self):
        self.stations[0]["zone"] = "jaw"
        with self.assertRaises(ValueError):
            self.solve()

    def test_no_transfer_to_primary(self):
        self.camera["role"] = "primary"
        with self.assertRaises(ValueError):
            self.solve()

    def test_gradient_and_neck_vetoes_are_independent(self):
        old = np.zeros_like(self.xyz)
        new = old.copy()
        new[0, 1] = 0.5
        self.assertFalse(jaw.surface_check(self.xyz, self.tri, old, new, [2])["passed"])
        constant = old + 0.01
        self.assertFalse(
            jaw.surface_check(self.xyz, self.tri, old, constant, [2])["passed"]
        )

    def test_native_missing_contact_or_one_regression_prevents_review(self):
        def result():
            return jaw.assess("profile", self.shots, self.native)

        self.assertTrue(result()["visual_review"])
        self.assertFalse(result()["applied"])
        self.native["throat"].update(candidate=10.0, again=10.0)
        self.assertEqual(result()["blocked"], ["throat"])
        self.native["throat"]["candidate"] = None
        self.assertFalse(result()["visual_review"])

    def test_locked_light_and_distinct_receipts(self):
        self.shots[3]["id"] = self.shots[2]["id"]
        self.assertFalse(
            jaw.assess("profile", self.shots, self.native)["visual_review"]
        )
        self.shots[3].update(id="unique", light="other")
        self.assertFalse(
            jaw.assess("profile", self.shots, self.native)["visual_review"]
        )


if __name__ == "__main__":
    unittest.main()
