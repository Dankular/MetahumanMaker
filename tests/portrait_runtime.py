"""Synthetic worker regressions. Requires NumPy and optional geometry/ML libraries."""
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_runtime as runtime
import portrait_runtime_surfaces as surface

DNA = 'd' * 64


def check(key, **data):
    report = runtime.evaluate({'dna': DNA, key: dict(dna=DNA, **data)})
    json.dumps(report, allow_nan=False)
    return report[key]


class Fit(unittest.TestCase):
    def body(self):
        view = dict(at=[0., 0., 0.], ahead=[0., 0., 1.], right=[1., 0., 0.],
                    down=[0., 1., 0.], wh=[1024, 1024], f=1024., focal=1024.)
        base = dict(source='capture', view=view, body=True, target={'wrist': [512., 512.]},
                    joints={'wrist': [2., 0., 100.]})
        other = dict(view, at=[1., 0., 0.])
        pose = dict(source='capture', view=other, body=True, joints={'wrist': [1., 0., 100.]})
        actual = dict(errors_px={'wrist': 0.}, clothing=['garment'], applied=True, accepted=True)
        observed = dict(source='capture', view=other, body=True, articulated=actual)
        return dict(fit=dict(dna=DNA, shots=[base]),
                    articulation=dict(dna=DNA, views=[pose], sizes={}),
                    observed=dict(dna=DNA, shots=[observed]),
                    proportions=dict(dna=DNA, sizes={}, profile={}, views=[dict(source='capture')]))

    def test_isolate_camera_from_joint_displacement(self):
        job = self.body()
        result = check('body', **job)['views'][0]
        self.assertAlmostEqual(result['baseline_px']['wrist'], 20.48)
        self.assertAlmostEqual(result['camera_only_px']['wrist'], 10.24)
        self.assertAlmostEqual(result['posed_px']['wrist'], 0.)
        self.assertFalse(result['holds'])
        job['observed']['shots'][0]['articulated']['clothing'].clear()
        self.assertTrue(check('body', **job)['views'][0]['holds'])

    def test_mixed_poses_and_unsupported_body_scale(self):
        job = self.body()
        job['articulation']['views'][0]['source'] = 'another'
        with self.assertRaisesRegex(ValueError, 'body source'):
            check('body', **job)
        job = self.body()
        job['proportions']['profile']['shoulder'] = 1.03
        with self.assertRaisesRegex(ValueError, 'scale'):
            check('body', **job)

    def test_different_directions_both_sides_required(self):
        sample = dict(eligible=True, ratio=1.09, projected_px=100., side_px=[4.5, 4.5], view_ray=[0., 0., 1.])
        other = dict(sample, view_ray=[1., 0., 0.])
        self.assertEqual(runtime._scale([sample, sample])[0], 1.)
        self.assertEqual(runtime._scale([sample, other])[0], 1.04)
        self.assertEqual(runtime._scale([sample, dict(other, side_px=[4.5, -1.])])[0], 1.)

    def test_clean_build_changed_checkpoints_and_untrusted_view(self):
        here = Path(__file__).resolve()
        record = dict(dna=DNA, files={here.name: sha256(here.read_bytes()).hexdigest()})
        view = dict(trusted=True, regions={name: dict(visible=True, reviewed=True, before=1., after=.8)
                    for name in ('nose', 'jaw', 'hair', 'brows', 'makeup', 'lips')})
        inputs = dict(workspace=here.parent, source_dna='a' * 64, views=[view, dict(view, trusted=False)],
                      steps={'fit': record})
        result = check('transfer', **inputs)
        self.assertFalse(result['complete_evidence'])
        self.assertEqual(result['pending_regions']['1'], ['nose', 'jaw'])
        record['files'][here.name] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Changed build artifact'):
            check('transfer', **inputs)


class Metrics(unittest.TestCase):
    def test_csv_timing_channels_and_lod(self):
        stream = io.StringIO('ID,GPU,Wall,LOD\n5,2,4,0\n6,4,25,1\n')
        with patch('builtins.open', return_value=stream):
            rows = runtime.read_trace('unused', dict(frame='ID', gpu_ms='GPU', frame_ms='Wall', lod='LOD'))
        report = check('performance', frames=rows, budget_ms=16.67)
        self.assertEqual(report['transitions'], [6])
        self.assertEqual(report['missed_budget'], [6])
        self.assertEqual(report['metrics']['gpu_ms']['maximum'], 4.)
        self.assertIn('solver_ms', report['missing'])

    def test_matched_texture_cuts_misses_seams_and_density(self):
        control, virtual = [], []
        for i in range(3):
            rgb = np.zeros((2, 2, 3))
            row = dict(frame=i, camera=i, cut=i == 2, lighting='key', pose='idle',
                       texels_per_mm=8., map_sha256='1' * 64, mip=0, frame_ms=8., gpu_ms=5.,
                       resident_bytes=64, rgb=rgb)
            control.append(dict(row, fully_resident=True, seam_mask=[[True, False], [True, False]]))
            test = rgb.copy()
            test[:, 0, :] = .12
            virtual.append(dict(row, rgb=test, mip=1, page_misses=i, resident_bytes=32))
        result = check('textures', resident=control, virtual=virtual, budget_ms=16.)
        self.assertTrue(result['camera_motion'] and result['cut_observed'])
        self.assertEqual(result['pairs'][2]['misses'], 2)
        self.assertEqual(result['pairs'][0]['interior_error']['maximum'], 0.)
        self.assertAlmostEqual(result['pairs'][0]['seam_error']['maximum'], .12)
        virtual[0]['texels_per_mm'] = 2.
        with self.assertRaisesRegex(ValueError, 'comparator'):
            check('textures', resident=control, virtual=virtual, budget_ms=16.)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional CPU training worker')
    def test_unseen_decoder_and_live_repeat(self):
        x = np.arange(32, dtype=np.float32).reshape(16, 2) / 32.
        y = np.tile(x[:, :1], (1, 3))
        samples = {'a': {'edge': (x, y, y)}, 'b': {'edge': (x / 2., y / 2., y / 2.)}}
        folds = {'view': dict(train=['a'], holdout=['b'])}
        result = check('decoder', samples=samples, folds=folds, steps=4)
        self.assertGreater(result['folds']['view']['cost']['weights_bytes'], 0)
        self.assertEqual(result['folds']['view']['outside_repeat']['b'], ['edge'])
        self.assertIsNone(result['native_gpu_ms'])
        folds['view']['train'].append('b')
        with self.assertRaisesRegex(ValueError, 'holdout'):
            check('decoder', samples=samples, folds=folds, steps=4)


class Surfaces(unittest.TestCase):
    def setUp(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [.5, .5, .5]])
        self.mesh = dict(vertices=[x, x + .25], faces=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])

    def test_hair_roots_follow_face_without_reseeding(self):
        mesh = dict(self.mesh, labels=['cheek', 'jaw', '', 'cheek'], root_faces=[0] * 100)
        result = surface.extend_vellus(mesh, {'cheek': 20., 'jaw': 10.}, .4, 15)
        self.assertEqual(set(result['triangles']), {1, 3})
        self.assertTrue(np.allclose(result['points'][1] - result['points'][0], .25))
        self.assertTrue(np.allclose(result['barycentric'].sum(axis=1), 1.))
        again = surface.extend_vellus(mesh, {'cheek': 20., 'jaw': 10.}, .4, 15)
        np.testing.assert_array_equal(result['points'], again['points'])

    @unittest.skipUnless(importlib.util.find_spec('igl'), 'Optional libigl worker')
    def test_deforming_surface_holds_seam_topology(self):
        posed, triangles, result = surface.subdivide(dict(self.mesh, weights=np.ones(5)))
        self.assertEqual(len(triangles), 16)
        np.testing.assert_allclose(posed[1] - posed[0], .25)
        self.assertEqual(result['flips'], [0, 0])
        self.assertEqual(result['seam_samples'], 8)
        self.assertEqual(result['seam_gap_mm'], [0., 0.])
        self.assertGreater(min(result['max_delta_mm']), 0.)

    def test_missing_and_failed_outline_remain_visible(self):
        fields = {'nose': {'outline': dict(coverage=.3), 'shadow': dict(coverage=1., p95=1.5)}}
        audit = dict(signature=dict(inputs='c' * 64), tests={'turn': fields}, seconds={'turn': 1.})
        result = check('surfaces', audit=audit, capture_sha256='c' * 64)
        self.assertTrue(all(v['hold'] for v in result['paired_edges']['turn']['nose'].values()))
        self.assertFalse(result['automatic_lod_verified'])


if __name__ == '__main__':
    unittest.main()
