"""Synthetic closed volumes only. No project, patient or actor data."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_anatomy_shoulder as shoulder


def box(radius, center):
    x = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
    f = np.array([[0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
                  [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
                  [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])
    return x * radius + center, f


def case():
    x, f = box(.5, [0., 0., 0.])
    y, t = box(.3, [0., 1.1, 0.])
    return dict(blade=(x, x.copy(), f), collar=(y, y.copy(), t), center_cm=np.zeros(3),
                upper_arm=[box(.22, [1.1, 0., 0.])] * 2,
                muscle=[box(.2, [-1., 0., 0.]), box(.25, [-.7211, .092, .04])],
                skin={0: box(2., [0., 0., 0.])}, controls=[0], penalty=1.,
                skin_target_mm=1., skin_support_mm=1.5, contact_target_mm=.5,
                rotation_bound=.2, shift_bound_mm=5., reach_mm=3., pitch_mm=.37,
                muscle_allowance_mm=.7, bone_allowance_mm=.5,
                max_samples=200000, target_faces=300, max_loss_fraction=.15, shape_limit_mm=3.)


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('igl', 'cv2', 'skimage', 'scipy')),
                     'Missing numerical shoulder dependencies')
class Shoulder(unittest.TestCase):
    def test_alignment_preserves_affine_and_rejects_mirror(self):
        x, f = box(1., [2., 4., 1.])
        target = x * [1.1, .8, 1.] + [.1, .4, .5]
        mesh, info = shoulder.register(x, target, f)
        self.assertAlmostEqual(info['volume_cm3'], 8. * .88)
        np.testing.assert_allclose(mesh[0], target)
        for invalid in [target * [-1., 1., 1.], target[:-1]]:
            with self.assertRaises(ValueError):
                shoulder.register(x, invalid, f)

    def test_unseen_pose_participates_in_contact_envelope(self):
        from igl import predicates
        data = case()
        x, y, f = data['blade']
        initial = x.copy()
        crossing = data['muscle'][1]
        self.assertTrue(predicates.find_intersections(x, f, *crossing)[0])
        blade, collar, report = shoulder.fit(**data)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report['replay_required'])
        self.assertEqual(report['tested_frames'], 2)
        self.assertFalse(predicates.find_intersections(*blade, *crossing)[0])
        self.assertGreater(report['volume_ratio'], .85)
        self.assertLess(report['volume_ratio'], 1.)
        np.testing.assert_array_equal(initial, x)
        np.testing.assert_array_equal(initial, y)
        np.testing.assert_allclose(collar[0], data['collar'][0])

    def test_refuses_bad_controls_and_excessive_changes(self):
        for limit in [dict(shape_limit_mm=.01), dict(max_samples=1),
                      dict(skin={0: (np.zeros((3, 3)), np.array([[0, -1, 2]]))}), dict(controls=[1]),
                      dict(max_loss_fraction=.0001), dict(contact_target_mm=0.)]:
            with self.subTest(field=limit), self.assertRaises(ValueError):
                shoulder.fit(**dict(case(), **limit))

    def test_fails_when_skin_translation_exceeds_budget(self):
        x, t = box(.45, [0., .45, 0.])
        with self.assertRaisesRegex(ValueError, 'within reach'):
            shoulder._translate((x, t), [box(1., [0., 0., 0.])], .22, .08)


if __name__ == '__main__':
    unittest.main()
