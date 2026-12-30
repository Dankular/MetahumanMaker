"""Synthetic fold evidence at immutable camera and sensor sizes."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_fold_aperture as sensor


class Aperture(unittest.TestCase):
    def setUp(self):
        xys = [(80, 165), (140, 176), (190, 182), (260, 194), (330, 201)]
        roles = ["guard", "target", "target", "withheld", "withheld"]
        rows = {
            str(i): dict(centre=[x, y], reference=y + (2 if i else 0), noise=0.25, mode=roles[i])
            for i, (x, y) in enumerate(xys)
        }
        self.plan = sensor.protocol(size=2048, width=400, stations=rows)
        self.shots = [
            dict(id=str(n), camera=dict(role="oblique"), light=5, pose=6, quality=7, optical=8)
            for n in range(5)
        ]

    def observe(self, shift, spot=0):
        rgb = np.full((2048, 2048, 3), [172, 121, 94], np.uint8)
        for key, row in self.plan["stations"].items():
            x, y = row["centre"]
            x = round(x * 5.12)
            if key != "0":
                y += shift
            t = (np.arange(2048) + 0.5) / 5.12 - y
            rgb[:, x - 19 : x + 20] -= (64 * np.exp(-0.5 * t**2)).astype(np.uint8)[:, None, None]
            if key == "2" and spot:
                i, j = round(y * 5.12 - 0.5), round(row["centre"][0] * 5.12 - 0.5)
                rgb[i - spot + 1 : i + spot, j - spot + 1 : j + spot] = [0, 0, 0]
        return sensor.observe(rgb, self.plan)

    def test_strict_two_scales_and_holdout(self):
        self.assertEqual(self.plan["apertures"], [3, 5])
        a, b = self.observe(0), self.observe(1)
        self.assertTrue(sensor.assess(self.plan, self.shots, [a, a, b, b, a])["both_supported"])
        self.assertFalse(sensor.assess(self.plan, self.shots, [a, a, b, b, b])["both_supported"])
        b["3"]["3"] = a["3"]["3"]
        self.assertFalse(sensor.assess(self.plan, self.shots, [a, a, b, b, a])["both_supported"])

    def test_raw_veto_is_retained(self):
        a, b = self.observe(0, spot=1), self.observe(1)
        q = sensor.assess(self.plan, self.shots, [a, a, b, b, a])
        self.assertIn("2", q["raw"]["missing"])
        self.assertTrue(q["both_supported"])
        a = self.observe(0, spot=6)
        self.assertFalse(sensor.assess(self.plan, self.shots, [a, a, b, b, a])["both_supported"])

    def test_protocol_and_exposure(self):
        with self.assertRaises(ValueError):
            sensor.protocol(size=1024, width=400, stations=self.plan["stations"])
        self.shots[-1]["pose"] = 0
        with self.assertRaises(ValueError):
            sensor.assess(self.plan, self.shots, [{}] * 5)
        self.plan["red_min"] = 57
        with self.assertRaises(ValueError):
            self.observe(0)


if __name__ == "__main__":
    unittest.main()
