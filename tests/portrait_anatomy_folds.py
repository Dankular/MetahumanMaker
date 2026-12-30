"""IPC response controls on synthetic motions."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_anatomy_folds as folds


def fixture():
    x = np.array([[0., 0., 0.], [3., 0., 0.], [0., 3., 0.],
                  [.2, .2, 1.], [1., .2, 1.], [.2, 1., 1.],
                  [8., 0., 0.], [9., 0., 0.], [8., 1., 0.]])
    delta = np.zeros((10, 2, 3))
    delta[2:4, 0, 2] = -1.5
    delta[:, 1, 0] = .01
    return dict(vertices=np.tile(x, (10, 1, 1)), faces=np.arange(9).reshape(3, 3),
                patch=np.array([3, 6]), offsets=delta, motions=[(0, 6), (6, 10)], max_passes=3)


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('igl', 'ipctk')), 'Missing contact backend')
class FoldControl(unittest.TestCase):
    def test_limits_only_new_pairs_and_keeps_motion_endpoints(self):
        data = fixture()
        initial = data['offsets'].copy()
        alpha, row = folds.limit(**data)
        json.dumps(row, allow_nan=False)
        self.assertEqual(row['rows'], [0])
        self.assertEqual(row['attempts'][0], {'2': [[0, 1]], '3': [[0, 1]]})
        self.assertEqual(row['attempts'][-1], {})
        self.assertEqual(row['unverified_intervals'], 9)
        self.assertTrue(0. < alpha[2, 0] < 2./3.)
        self.assertTrue(alpha[2, 0] < alpha[1, 0] < 1.)
        np.testing.assert_array_equal(alpha[:, 1], 1.)
        np.testing.assert_array_equal(alpha[[0, 5, 6, 7, 8, 9]], 1.)
        np.testing.assert_array_equal(initial, data['offsets'])

    def test_preexisting_contact_remains_visible(self):
        data = fixture()
        data['vertices'][:, 3, 2] = -.1
        alpha, row = folds.limit(**data)
        np.testing.assert_array_equal(alpha, 1.)
        self.assertEqual(row['prior_pairs_per_frame'], [1] * 10)

    def test_rejects_bad_correspondence_and_scope(self):
        for invalid in [dict(patch=[3, 3]), dict(patch=[4, 12]), dict(motions=[(0, 4), (3, 5)]),
                        dict(motions=[(6, 10)]), dict(motions=[(2, 6)]), dict(max_passes=0)]:
            with self.subTest(field=invalid), self.assertRaises(ValueError):
                folds.limit(**dict(fixture(), **invalid))


if __name__ == '__main__':
    unittest.main()
