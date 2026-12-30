"""Portable motion and simulation regression tests. No licensed data or UI."""
from pathlib import Path
import importlib.util
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_anatomy as anatomy
import portrait_anatomy_articulation as hip
import portrait_anatomy_transfer as transfer
import portrait_anatomy_response as response
import portrait_anatomy_rebind as rebind
import portrait_anatomy_lods as lods
import portrait_anatomy_constraints as support
import portrait_anatomy_ue as stage

DNA = 'd' * 64
POINTS = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
TRIANGLES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
IGL = importlib.util.find_spec('igl') is not None


def run(section, **kwargs):
    report = anatomy.evaluate({'dna': DNA, section: dict(dna=DNA, **kwargs)})
    json.dumps(report, allow_nan=False)
    return report[section]


class Rebind(unittest.TestCase):
    def setUp(self):
        self.x = np.vstack((POINTS + [2., 0., 0.], POINTS - [3., 0., 0.]))
        self.t = np.arange(8).reshape((2, 4))
        self.src = dict(carrier=[0, 0, 0], lower=[[6, 0, 0], [-6, 0, 0]],
                        upper=[[7, 0, 4], [-7, 0, 4]])
        self.dst = dict(carrier=[0, 2, 1], lower=[[5, 0, 0], [-5, 0, 0]],
                        upper=[[6, 0, 4], [-6, 0, 6]])

    def test_registration(self):
        fitted, info = rebind.fit(self.x, self.t, source=self.src, recipient=self.dst, midline_mm=1.)
        np.testing.assert_allclose(info['scale'], [10./12., .96, 1.25])
        np.testing.assert_allclose(info['height_error_mm'], [10., -10.])
        self.assertLess(info['max_relative_volume_change'], 1.e-12)
        origin, _ = rebind.fit(fitted, self.t, source=self.dst, recipient=self.src, midline_mm=1.)
        np.testing.assert_allclose(origin, self.x, atol=1.e-10)
        json.dumps(info, allow_nan=False)

    def test_rejects_mirror_weld_and_midline(self):
        cross = self.t.copy()
        cross[0, 0] = 4
        bad = dict(self.dst, upper=self.dst['upper'][::-1])
        for t, target, gap in ((cross, self.dst, 0.), (self.t, bad, 0.), (self.t, self.dst, 20.)):
            with self.assertRaises(ValueError):
                rebind.fit(self.x, t, source=self.src, recipient=target, midline_mm=gap)

    @unittest.skipUnless(IGL, 'requires libigl')
    def test_projection(self):
        y = np.array([[2.2, .2, -.5], [-2.9, .1, -.4]])
        f = np.vstack((TRIANGLES, TRIANGLES + 4))
        result = rebind.project(self.x, f, y, radius_cm=.6)
        reconstructed = (self.x[result['parents']] * result['weights'][:, :, None]).sum(1)
        np.testing.assert_allclose(reconstructed - result['offsets_cm'], y)
        np.testing.assert_allclose(result['offsets_cm'][:, 2], [.5, .4])
        with self.assertRaises(ValueError):
            rebind.project(self.x, f, y, radius_cm=.4)
        with self.assertRaises(ValueError):
            rebind.project(self.x, TRIANGLES, y, radius_cm=10.)


@unittest.skipUnless(IGL, 'requires libigl')
class CoarseTransfer(unittest.TestCase):
    def test_scoped_weight_transfer(self):
        coarse = (POINTS, TRIANGLES, np.tile((1., 0.), (4,1)))
        high = (POINTS, TRIANGLES, np.tile((0., 1.), (4,1)))
        w, info = lods.propose(coarse, high, contacts=[0,1], locked=[1], max_influences=2)
        np.testing.assert_array_equal(w.toarray(), [[0,1], [1,0], [.5,.5], [.5,.5]])
        self.assertEqual(info['added_bones'], [1])
        self.assertEqual(info['changed'], [0,2,3])
        with self.assertRaises(ValueError):
            lods.propose(coarse, high, contacts=[0], locked=[0], max_influences=2)

    def test_motion_support(self):
        rows = lods.support(TRIANGLES, TRIANGLES, [(POINTS, POINTS+3.),(POINTS, POINTS+.15)])
        self.assertEqual(rows['crossings'][0], 0)
        self.assertTrue(rows['contacts'] and rows['crossings'][1] and not rows['locked'])
        with self.assertRaises(ValueError):
            lods.support(TRIANGLES, TRIANGLES, [])


class Support(unittest.TestCase):
    def setUp(self):
        self.v = np.vstack([POINTS[:3], POINTS[:3] + [0., 0., 1.]])
        self.args = dict(vertices_cm=self.v, boundary=[[0, 1, 2], [3, 5, 4]],
                         layer=[0]*3+[1]*3, point=np.arange(6),
                         face=[[3, 4, 5]]*3+[[0, 1, 2]]*3,
                         barycentric=np.vstack((np.eye(3), np.eye(3))),
                         young_pa=25000., poisson=.25, interface_scale=1.)

    def test_reciprocal_support_preserves_area_and_nonzero_rest(self):
        result = support.shear_links(**self.args)
        self.assertEqual(len(result['endpoints']), 3)
        self.assertAlmostEqual(result['support_m2'].sum(), .00005)
        self.assertAlmostEqual(result['stiffness_n_m'].sum(), 50.)
        warped = self.v.copy()
        warped[4, 2] += .2
        summary = support.measure(result, [self.v, self.v+1., warped])
        self.assertEqual(summary['worst_link'], [1, 4])
        self.assertEqual(summary['worst_frame'], 2)
        self.assertAlmostEqual(summary['max_strain'], .2)

    def test_fan_uses_only_existing_support(self):
        self.args['barycentric'][0] = [.5, .5, 0.]
        result = support.shear_links(**self.args)
        self.assertIn([0, 4], result['endpoints'].tolist())
        self.assertNotIn([0, 5], result['endpoints'].tolist())
        self.assertAlmostEqual(result['support_m2'].sum(), .00005)
        for kwargs in (dict(poisson=.5), dict(interface_scale=0.),
                       dict(layer=[1]*6), dict(barycentric=np.zeros((6, 3))),
                       dict(point=[0, 1, 2, 3, 4, 4])):
            with self.assertRaises(ValueError):
                support.shear_links(**dict(self.args, **kwargs))


@unittest.skipUnless(IGL, 'Install libigl in the geometry worker')
class Geometry(unittest.TestCase):
    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('ipctk', 'skimage', 'fast_simplification')),
                         'Optional signed distance and CCD tools')
    def test_partition_keeps_a_measured_envelope_and_rejects_bad_budget(self):
        from scipy.spatial import ConvexHull
        from itertools import product
        points = np.array(list(product((-1., 1.), repeat=3)))
        faces = ConvexHull(points).simplices.copy()
        reverse = np.linalg.det(points[faces]) < 0.
        faces[reverse] = faces[reverse, ::-1]
        first = (points, faces)
        second = (points + [1.8, 0., 0.], faces)
        # A nearby moving exterior rules out uniform expansion on this face.
        outside = (points + [3.95, 0., 0.], faces)
        settings = dict(source_cm3=[8., 8.], max_loss_fraction=.1, contact_mm=.05,
                        interface_mm=.8, extension_mm=.7, reach_mm=1.5, pitch_mm=.53,
                        target_faces=[2000, 2000], max_samples=400000,
                        skin_views=[outside], skin_margin_mm=1.)
        pair, report = anatomy.partition(first, second, **settings)
        self.assertAlmostEqual(report['intersection_cm3'], .8)
        self.assertTrue(report['native_rebind_required'])
        self.assertFalse(report['static_ccd']['uncertified'])
        self.assertLess(pair[1][0][:, 0].max(), outside[0][:, 0].min() - .1 + 1.e-6)
        with self.assertRaisesRegex(ValueError, 'sampling budget'):
            anatomy.partition(first, second, **dict(settings, max_samples=100))
        with self.assertRaisesRegex(ValueError, 'bounds'):
            anatomy.partition(first, second, **dict(settings, extension_mm=2.))

    def test_interior_tet_particles_do_not_create_boundary_holes(self):
        self.assertTrue(anatomy._closed(TRIANGLES * 2))
        self.assertFalse(anatomy._closed((TRIANGLES * 2)[:-1]))

    def pair(self, samples, relation='separate', continuous=False):
        first = dict(vertices=samples, faces=TRIANGLES)
        second = dict(vertices=[POINTS] * len(samples), faces=TRIANGLES)
        item = dict(first='inner', second='outer', relation=relation, margin_mm=.01)
        return run('contacts', meshes={'inner': first, 'outer': second}, pairs=[item],
                   continuous=continuous)['pairs'][0]

    def test_exact_crossing_and_full_containment_are_distinct(self):
        inside = .1 * POINTS + .2
        check = self.pair([POINTS + 2., POINTS + .1, inside])
        clear, hit, hidden = check['samples']
        self.assertEqual(clear['triangle_pairs'], 0)
        self.assertFalse(clear['holds'])
        self.assertGreater(hit['triangle_pairs'], 0)
        self.assertEqual(hidden['triangle_pairs'], 0)
        self.assertEqual(hidden['first_inside_second'], 4)
        self.assertIn('embedded surface', hidden['holds'])
        self.assertFalse(check['margin_verified'])
        self.assertFalse(self.pair([inside], 'inside')['samples'][0]['holds'])

    def test_bad_topology_or_nonfinite_motion_rejected(self):
        with self.assertRaises(ValueError):
            self.pair([POINTS * np.nan])
        with self.assertRaises(ValueError):
            self.pair([POINTS * 0.])

    @unittest.skipUnless(importlib.util.find_spec('ipctk'), 'Optional IPC Toolkit')
    def test_swept_contact_with_clear_endpoints(self):
        frames = [POINTS + [2., .1, .1], POINTS + [-2., .1, .1]]
        proof = self.pair(frames, continuous=True)
        self.assertTrue(all(not frame['holds'] for frame in proof['samples']))
        self.assertTrue(proof['ccd']['uncertified'])
        self.assertFalse(proof['margin_verified'])

    def test_pins_mass_convergence_and_local_inversion(self):
        poses = np.stack((POINTS, POINTS + .1))
        cage = dict(rest=POINTS, particles=poses, tetrahedra=[[0, 1, 2, 3]],
                    anchors=[0], pin_positions=poses[:, :1], density_kg_cm3=.001,
                    particle_mass_kg=np.full(4, .001 / 6.), refined_particles=poses.copy())
        cage['refined_particles'][1, 2, 2] += .011
        result = run('simulation', cages={'region': cage})['cages']['region']
        self.assertAlmostEqual(result['mass_kg'], .001 / 6.)
        self.assertAlmostEqual(result['maximum_relative_mass_error'], 3.)
        self.assertEqual(result['over_point_one_mm'], [1])
        self.assertEqual(result['inversions_by_frame'], [0, 0])
        poses[1, 3, 2] = -.1
        self.assertEqual(run('simulation', cages={'region': cage})['cages']['region']['inversions_by_frame'], [0, 1])


@unittest.skipUnless(IGL and importlib.util.find_spec('scipy'), 'Install geometry dependencies')
class Articulation(unittest.TestCase):
    def setUp(self):
        from scipy.spatial import ConvexHull
        # A spherical head displaced in the rest scan. The distal ring stays
        # at the rig's knee. Only boundary vertices are supplied.
        center = np.array([.15, -.1, .02])
        points = np.vstack([np.eye(3), -np.eye(3)[:2],
                            np.array([[1., 1., 1.]]) / np.sqrt(3.)]) + center
        ring = np.array([[.25, 0, -10.], [-.25, 0, -10.], [0., .25, -10.], [0., -.25, -10.]])
        v = np.vstack([points, ring])
        hull = ConvexHull(v)
        f = hull.simplices.copy()
        a, b, c = v[f].transpose(1, 0, 2)
        back = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0.
        f[back] = f[back, ::-1]
        t = np.stack([np.eye(4)] * 3)
        self.args = dict(support_radius_cm=1.5, loss_scale_cm=.1, socket_dilation=0.,
                         max_area_change=.28, min_normal_cos=.9)
        self.sides = {'first': dict(femur=(v, f), joint_cm=[0.]*3, knee_cm=[0., 0., -10.],
                                    socket={'rim': (POINTS + [2., 0., 0.], TRIANGLES)},
                                    femur_to_world=t.copy(), pelvis_to_world=t)}

    def test_registration_is_bounded_and_preserves_input_order(self):
        source = self.sides['first']['femur'][0].copy()
        fitted, metrics = hip.fit_hips(self.sides, **self.args)
        v = fitted['first']['femur'][0]
        np.testing.assert_array_equal(source, self.sides['first']['femur'][0])
        np.testing.assert_array_equal(source[-4:], v[-4:])
        np.testing.assert_allclose(metrics['first']['centre_cm'], [.15, -.1, .02], atol=1e-6)
        self.assertAlmostEqual(metrics['first']['radius_cm'], 1.)
        json.dumps(metrics, allow_nan=False)
        for controls in (dict(max_area_change=1e-8), dict(support_radius_cm=.1),
                         dict(socket_dilation=-.1)):
            with self.assertRaises(ValueError):
                hip.fit_hips(self.sides, **dict(self.args, **controls))

    def test_shared_field_transfers_without_changing_stationary_points(self):
        fixed = POINTS + [0., 0., 10.]
        source = np.vstack([POINTS, fixed])
        faces = np.vstack([TRIANGLES, TRIANGLES + 4])
        fitted, extra, y, checks = transfer.transfer_hips(
            self.sides, pelvic_neighbors={'base': (POINTS, TRIANGLES)},
            tissue=(source, faces), **self.args)
        np.testing.assert_array_equal(y[4:], fixed)
        np.testing.assert_allclose(y[:4], extra['base'][0])
        self.assertGreater(np.linalg.norm(y[:4] - POINTS), 0.)
        self.assertIn('first', fitted)
        json.dumps(checks, allow_nan=False)

    def test_projection_limits_a_thin_surface_and_leaves_other_islands_fixed(self):
        v = np.vstack([POINTS, POINTS + 2.])
        y = v.copy()
        y[1, 0] *= 1.5
        out, receipt = transfer._repair(v, y, np.vstack([TRIANGLES, TRIANGLES + 4]), .28, .9)
        self.assertGreater(receipt['projected_vertices'], 0)
        self.assertLessEqual(receipt['area_max'], 1.28)
        self.assertGreater(receipt['normal_min'], .9)
        np.testing.assert_array_equal(out[4:], v[4:])
        with self.assertRaises(ValueError):
            transfer._repair(v, y, np.array([[0, 0, 1]]), .28, .9)

    @unittest.skipUnless(importlib.util.find_spec('ipctk'), 'Install IPC Toolkit')
    def test_sweeps_only_named_paths_and_reports_intermediate_collision(self):
        fitted, _ = hip.fit_hips(self.sides, **self.args)
        kwargs = dict(names=['start', 'one', 'two'], paths=[['start', 'one'], ['start', 'two']],
                      margin_mm=0.)
        self.assertTrue(hip.check_hips(self.sides, fitted, **kwargs)['pairs_verified'])
        self.sides['first']['femur_to_world'][1, 0, 3] = 5.
        trial = hip.check_hips(self.sides, fitted, **kwargs)
        self.assertFalse(trial['pairs_verified'])
        row = trial['sides']['first']['rim']
        self.assertFalse(any(q['holds'] for q in row['after'].values()))
        self.assertTrue(row['sweeps'][0]['uncertified'])
        self.assertFalse(row['sweeps'][1]['uncertified'])
        with self.assertRaises(ValueError):
            hip.check_hips(self.sides, fitted, **dict(kwargs, paths=[['start', 'one']]))


class Response(unittest.TestCase):
    def setUp(self):
        x = np.arange(20, dtype=float)
        p = np.zeros((20, 2, 3))
        p[:, 0, 0] = .05 * np.cos(x)
        p[:, 1, 0] = .07 * np.sin(x)
        b = np.repeat(np.diag([1., 1., 1.03])[None], len(x), axis=0)
        drives = response._drivers(p, b, 1. / 60.)
        y = drives.copy()
        y[1:] += .3 * drives[:-1]
        self.clip = dict(world_cm=p, basis=b, local_mm=y)
        self.args = dict(history=2, dt=1. / 60., regularization=1.e-7)

    def test_streaming_is_causal_and_matches_affine_training(self):
        model = response.fit([self.clip, self.clip], **self.args)
        player = response.Player(model)
        infer = lambda: np.stack([player.step(p, b) for p, b in zip(
            self.clip['world_cm'], self.clip['basis'])])
        first = infer()
        np.testing.assert_allclose(first, self.clip['local_mm'], atol=1e-6)
        report = response.assess(model, self.clip, regions={'a': [0], 'b': [1]}, motion=(4, 17))
        self.assertEqual(report['regions']['a']['motion']['worse_frames'], [])
        self.assertEqual(report['training_frames'], 40)
        json.dumps(report, allow_nan=False)
        player.reset()
        self.clip['world_cm'][10:] += 1.
        other = infer()
        np.testing.assert_array_equal(first[:10], other[:10])
        self.assertFalse(np.array_equal(first[10:], other[10:]))

    def test_response_requires_finite_paired_points_and_separate_regions(self):
        model = response.fit([self.clip], **self.args)
        with self.assertRaises(ValueError):
            response.assess(model, self.clip, regions={'a': [0, 1], 'b': [1]}, motion=(4, 17))
        self.clip['basis'][0] = 0.
        with self.assertRaises(ValueError):
            response.fit([self.clip], **self.args)


class Deformation(unittest.TestCase):
    def clips(self):
        def clip(values):
            x = np.asarray(values, dtype=float)[:, None]
            target = 2. * x[:, :, None] * np.ones((1, 2, 3))
            return dict(features=x, corrections_mm=target)
        clips = dict(bend=clip([0., .5, 1.]), return_motion=clip([.75, .3]))
        clips['return_motion']['lod_offsets_mm'] = {'coarse': np.full((2, 2, 3), .3)}
        return dict(clips=clips, train=['bend'], holdout=['return_motion'],
                    origin='synthetic', regions={'left': [0], 'right': [1]})

    def test_holdout_cost_regions_and_transition(self):
        record = run('deformer', **self.clips())
        self.assertEqual(record['training_frames'], 3)
        self.assertGreater(record['model_bytes'], 0)
        row = record['held_out']['return_motion']
        self.assertEqual(row['cpu_ms']['count'], 2)
        for side in ('left', 'right'):
            self.assertLess(max(row['regions'][side]['peak_mm']), .001)
        self.assertAlmostEqual(row['lod']['coarse']['transition_mm'][0], .3 * np.sqrt(3.))
        self.assertFalse(record['native_ml_deformer'])

    def test_blocked_native_labels_and_leakage(self):
        job = self.clips()
        job['origin'] = 'validated_cache'
        with self.assertRaisesRegex(ValueError, 'Cache'):
            run('deformer', **job)
        job = self.clips()
        job['train'].append('return_motion')
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            run('deformer', **job)

    def test_mixed_dna(self):
        with self.assertRaisesRegex(ValueError, 'identity'):
            anatomy.evaluate(dict(dna=DNA, contacts=dict(dna='0' * 64)))

    def test_incomplete_receipts(self):
        item = dict(job=dict(sha256=DNA, targets={'test': 'tet'}, frames=5), layers={'test': dict(frames=4)})
        with self.assertRaisesRegex(ValueError, 'Partial'):
            run('simulation', smoke=item)


class NativeGraph(unittest.TestCase):
    def job(self):
        return dict(dna=DNA, run='e' * 32, layers=[
            dict(name='upper', mesh='/Game/Input/Soft', mesh_hash='a' * 64, kind='muscle',
                 bone='/Game/Input/Rigid', bone_hash='b' * 64, density_kg_cm3=.001, anchors={'joint': 2.})])

    def test_no_fat_activation_or_guessing_pin_location(self):
        job = self.job()
        stage._validate(job)
        job['layers'][0]['kind'] = 'fat'
        with self.assertRaises(ValueError):
            stage._validate(job)
        job = self.job()
        job['layers'][0]['anchors'] = {}
        with self.assertRaises(ValueError):
            stage._validate(job)

    def test_private_project_package_boundaries(self):
        job = self.job()
        job['layers'][0]['mesh'] = '/Game/../Elsewhere'
        with self.assertRaises(ValueError):
            stage._validate(job)
        job = self.job()
        job['layers'].append(job['layers'][0])
        with self.assertRaises(ValueError):
            stage._validate(job)

    def test_tet_graph_connects_native_pins_to_terminal(self):
        from unittest.mock import MagicMock
        u = MagicMock()
        editor = u.DataflowEditorBlueprintLibrary
        editor.add_dataflow_node.side_effect = lambda graph, kind, name, position: name
        stage._tet(u, 'graph', MagicMock(), self.job()['layers'][0])
        editor.connect_dataflow_nodes.assert_any_call(
            'graph', 'Bone_joint', 'BoneIndexOut', 'Pin_joint', 'BoneIndexIn')
        editor.connect_dataflow_nodes.assert_any_call(
            'graph', 'BoundSurface', 'Collection', 'FleshAssetTerminal', 'Collection')
        with patch.object(editor, 'connect_dataflow_nodes', return_value=False):
            with self.assertRaisesRegex(ValueError, 'connection'):
                stage._tet(u, 'graph', MagicMock(), self.job()['layers'][0])


if __name__ == '__main__':
    unittest.main()
