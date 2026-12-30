"""Synthetic tests for support transfer. No project or editor inputs."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_anatomy_support as support


def sample():
    x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    f = np.array([[0, 1, 2]])
    w = np.array([[.15, .85, 0.], [.85, .15, 0.], [.15, .85, 0.]])
    other = np.tile([.1, .1, .8], (3, 1))
    poses = np.tile(np.eye(4), (3, 3, 1, 1))
    poses[:, 1, 0, 3] = [0., .4, .8]
    return dict(meshes=[(x, f, w), (x + [0., 0., 1.], f, other)], matrices=poses,
                arm=0, forearm=1, excluded=[2], min_area=.5, max_area=2.,
                proximal_scale=.5, regularization=.1, max_entries=100)


@unittest.skipUnless(importlib.util.find_spec('igl'), 'Missing libigl')
class Support(unittest.TestCase):
    def test_given_original_rows_only(self):
        data = sample()
        old = data['meshes'][0][2].copy()
        proposed, report = support.balance(**data)
        json.dumps(report, allow_nan=False)
        self.assertFalse(report['native'] or report['contacts_verified'])
        self.assertLess(report['layers'][0]['before_min'], .5)
        self.assertGreater(report['layers'][0]['after_min'], .5)
        self.assertIsNotNone(report['layers'][0]['solver'])
        self.assertAlmostEqual(report['layers'][1]['peak_exclusion'], .8)
        np.testing.assert_array_equal(old, data['meshes'][0][2])
        for (x, f, w), (p, t, weights) in zip(data['meshes'], proposed):
            np.testing.assert_array_equal(x, p)
            np.testing.assert_array_equal(f, t)
            np.testing.assert_allclose(weights.sum(1), 1.)
            self.assertTrue((weights >= 0.).all() and (weights[:, 2] == 0.).all())
            self.assertTrue((weights[w == 0.] == 0.).all())

    def test_rejects_bad_limits_and_missing_support(self):
        data = sample()
        for change in (dict(max_entries=1), dict(excluded=[0]), dict(arm=1),
                       dict(regularization=0.), dict(min_area=1.)):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                support.balance(**dict(data, **change))
        data['meshes'][0][2][:] = [0., 0., 1.]
        with self.assertRaisesRegex(ValueError, 'excluded'):
            support.balance(**data)

    def test_unsupported_collapse_cannot_pass(self):
        data = sample()
        data['meshes'][0][2][:] = [[0., 1., 0.], [1., 0., 0.], [0., 1., 0.]]
        with self.assertRaisesRegex(ValueError, 'shared'):
            support.balance(**data)


if __name__ == '__main__':
    unittest.main()
