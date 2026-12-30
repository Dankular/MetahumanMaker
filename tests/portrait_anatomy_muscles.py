"""Numerical tests for a calibrated arm proposal. All data are synthetic."""
from pathlib import Path
import importlib.util
import json
import sys
import unittest

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_anatomy_muscles as muscles

REQUIRED = ('igl', 'fast_simplification', 'skimage')


def ellipsoid(center, dimensions):
    theta, z = np.arange(256) * 2.39996323, np.linspace(-1., 1., 256)
    r = np.sqrt(np.maximum(0., 1. - z ** 2))
    xyz = np.c_[z, r * np.cos(theta), r * np.sin(theta)] * dimensions + center
    tri = ConvexHull(xyz).simplices.copy()
    a, b, c = xyz[tri].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * (a - center)).sum(1) < 0.
    tri[flip] = tri[flip, ::-1]
    d = xyz[:, 0]
    left = np.clip(-d, 0., 1.)
    right = np.clip(d - 10., 0., 1.)
    return xyz, tri, np.c_[left, 1. - left - right, right]


def fixture():
    heads = [ellipsoid([5., 1., z], [6., 1., .9]) for z in (-.70, .70)]
    bone = ellipsoid([5., -.50, 0.], [5., 1., .65])
    body, f, _ = ellipsoid([5., 0., 0.], [11., 6., 6.])
    mats = np.tile(np.eye(4), (2, 3, 1, 1))
    mats[1, :, 0, 3] = 2.
    return dict(heads=heads, bones=[bone], skin=([body, body + [2., 0., 0.]], f),
                arm=1, forearm=2, matrices=mats, upper_cm=[0., 0., 0.], lower_cm=[10., 0., 0.],
                samples=16, pitch_mm=1., split_mm=1., contact_mm=.05, skin_margin_mm=1.5,
                extension_mm=2.4, reach_mm=3., max_loss_fraction=.15, target_faces=[1500, 1500],
                max_samples=500000)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in REQUIRED), 'Missing mesh dependencies')
class Pair(unittest.TestCase):
    def test_intersecting_heads_and_shaft(self):
        from igl import predicates
        data = fixture()
        source = data['heads']
        crossed = lambda x, y: bool(predicates.find_intersections(*x[:2], *y[:2], True)[0])
        self.assertTrue(crossed(*source))
        self.assertTrue(any(crossed(m, data['bones'][0]) for m in source))
        result, info = muscles.fit_pair(**data)
        json.dumps(info, allow_nan=False)
        self.assertFalse(info['native'] or info['contacts_verified'])
        self.assertEqual(len(result), 2)
        for (x, t, w), stats in zip(result, info['layers']):
            self.assertTrue(muscles.geometry._closed(t))
            self.assertFalse(predicates.find_self_intersections(x, t, True)[0])
            self.assertLessEqual(max(stats['endpoints_mm']), data['reach_mm'])
            self.assertLessEqual(abs(stats['loss_fraction']), data['max_loss_fraction'])
            np.testing.assert_allclose(w.sum(1), 1.)
            self.assertGreaterEqual(w.min(), 0.)
        for m in data['matrices']:
            posed = [(muscles._skin(x, w, m), f) for x, f, w in result]
            x, t, w = data['bones'][0]
            obstacle = muscles._skin(x, w, m), t
            self.assertFalse(crossed(*posed))
            self.assertFalse(any(crossed(item, obstacle) for item in posed))

    def test_unknown_orientation_and_trajectory(self):
        data = fixture()
        reflected = data['matrices'].copy()
        reflected[0, 0, 1, 1] = -1.
        for change in (dict(matrices=reflected), dict(matrices=reflected[1:]),
                       dict(upper_cm=data['lower_cm']), dict(forearm=1),
                       dict(arm=99), dict(lower_cm=[20., 0., 0.])):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                muscles.fit_pair(**dict(data, **change))

    def test_rejects_bad_support_and_unbounded_grid(self):
        data = fixture()
        for change in (dict(max_samples=100), dict(pitch_mm=-1.), dict(extension_mm=4.),
                       dict(bones=[]), dict(contact_mm=2.), dict(max_loss_fraction=1.)):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                muscles.fit_pair(**dict(data, **change))
        data['heads'][1][2][0, 1] = -1.
        with self.assertRaisesRegex(ValueError, 'binding'):
            muscles.fit_pair(**data)

    def test_volume_is_a_separate_gate(self):
        data = fixture()
        with self.assertRaisesRegex(ValueError, 'volume change'):
            muscles.fit_pair(**dict(data, max_loss_fraction=0.))


if __name__ == '__main__':
    unittest.main()
