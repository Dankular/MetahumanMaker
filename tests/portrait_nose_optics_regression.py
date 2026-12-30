"""Repeat checks for shared rays, uncertain edges and channel-specific holds."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_nose_optics as nose


CAM = dict(
    at=[0.0, 0.0, 0.0],
    right=[1.0, 0.0, 0.0],
    down=[0.0, 1.0, 0.0],
    ahead=[0.0, 0.0, 1.0],
    focal=840.0,
)


class Nose(unittest.TestCase):
    def setUp(self):
        p = np.full((478, 2), 512.0)
        p[[33, 263, 98, 327], 0] = [342, 682, 453, 571]
        p[6, 1] = 432.0
        image = np.random.default_rng(16).integers(0, 255, (1024, 1024), dtype=np.uint8)
        self.frames = [
            dict(landmarks=p.copy(), camera=CAM, grey=image, binding="matched", id=i)
            for i in range(6)
        ]

    def test_control_drift(self):
        self.frames[-1]["landmarks"][6, 1] += 5
        out = nose.repeated(self.frames[:3], other=self.frames[3:])
        self.assertTrue(out["local"]["root"]["stable"])
        self.assertTrue(out["shared"]["root"]["stable"])
        self.assertGreater(out["shared"]["root"]["max_detector_drift_px"], 4.9)
        self.frames[1]["grey"] = np.roll(self.frames[1]["grey"], 3, 1)
        moved = nose.repeated(self.frames[:3])
        self.assertFalse(moved["local"]["root"]["stable"])
        rows = {"one": dict(length_error_px=[[1.0, 4.0]], px_per_mm=2.0)}
        self.assertEqual(nose.bridge(rows, {"one": [moved]}, [0.1])["eligible_mm"], [])
        rows["one"]["length_error_px"].append([-1.0, 2.0])
        self.assertEqual(nose.bridge(rows, {"one": [out]}, [0.1])["eligible_mm"], [])

    def test_alars(self):
        sites = {}
        values = {}
        for side in ("left", "right"):
            tests = {
                f"nostril_dark_{side}_{n}": dict(status="improved", gain=2.0)
                for n in (60, 75)
            }
            sites[side + ".aperture"] = dict(stable=True)
            for z in (-54, -45, -36):
                sites[side + ".groove" + str(z)] = dict(stable=True)
                tests["groove_" + str(z)] = dict(status="protected", gain=0.0)
            values[side] = {
                k: dict(tests)
                for k in ("control", "repeat", "candidate", "again", "restored")
            }
        values["left"]["restored"]["groove_-36"] = dict(status="unobserved")
        sites["right.aperture"] = dict(stable=False)
        results = nose.alar(values, dict(local=sites))["sides"]
        self.assertTrue(results["left"]["aperture_60"]["improved"])
        self.assertFalse(results["left"]["groove_-36"]["protected"])
        self.assertFalse(results["right"]["aperture_60"]["protected"])

    def test_changed_bindings(self):
        with self.assertRaises(ValueError):
            nose.repeated(self.frames[:2] + [self.frames[0]])
        self.frames[-1]["binding"] = "other"
        with self.assertRaises(ValueError):
            nose.repeated(self.frames[:3], other=self.frames[3:])


if __name__ == "__main__":
    unittest.main()
