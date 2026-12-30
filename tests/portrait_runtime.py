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
import portrait_streaming as streaming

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
    def test_virtual_exact_page_return_after_cut(self):
        y,x = np.indices((32,32))
        texture = np.stack((x%2,y%2,(x+y)%2),axis=-1).astype('f4')
        frame = dict(uv=np.array([[.5,.5],[3.5,2.5]])/32,
                     derivatives=np.zeros((2,2,2)),seam=np.array([True,False]))
        cut = dict(frame,uv=frame['uv']+.5,cut=True)
        replay = streaming.replay(texture,[frame,frame,cut,cut],tile=8,border=1,capacity=1,uploads=1)
        self.assertFalse(replay['native_counter'])
        self.assertEqual(replay['page_bytes'],800)
        self.assertEqual([r['unique_misses'] for r in replay['frames']],[1,0,1,0])
        cold,warm,other,_ = replay['frames']
        self.assertEqual(cold['fallback_samples'],2)
        self.assertEqual(cold['requested_mip'],[2,0,0])
        self.assertEqual(cold['available_mip'],[0,0,2])
        self.assertGreater(cold['error']['total']['seam']['rmse'][0],0.)
        self.assertEqual(warm['error']['total']['interior']['rmse'],[0.,0.,0.])
        self.assertTrue(other['cut'])
        filtered = dict(frame,derivatives=np.full((2,2,2),.2))
        test = streaming.replay(texture,[filtered],tile=8,border=1)['frames'][0]
        self.assertEqual(test['fallback_samples'],0)
        self.assertEqual(test['requested_mip'],[0,0,2])
        self.assertGreater(test['error']['mip_only']['seam']['rmse'][0],0.)

    @unittest.skipUnless(importlib.util.find_spec('igl'), 'Optional Embree')
    def test_perspective_footprint_and_duplicate_uvs(self):
        camera = dict(at=[0,0,0],right=[1,0,0],down=[0,1,0],ahead=[0,0,1],focal=64.)
        vertices = np.array([[-1,-1,2],[1,-1,2],[1,1,2],[-1,1,2]])
        faces = np.array([[0,1,2],[0,2,3]])
        uv = ((vertices[:,:2]+1.)/2.)[faces]
        row = streaming.project(vertices,faces,uv,camera,width=64,step=3)
        np.testing.assert_allclose(row['derivatives'][:,0,0],1./64.,rtol=1.e-6)
        np.testing.assert_allclose(row['derivatives'][:,1,1],1./64.,rtol=1.e-6)
        self.assertFalse(row['seam'].any())
        uv[1] *= .5
        split = streaming.project(vertices,faces,uv,camera,width=64,step=3)
        self.assertTrue(split['seam'].any() and (~split['seam']).any())
        dense = streaming.project(vertices,faces,uv,camera,width=64,step=3,refine_seams=True)
        self.assertGreater(dense['seam'].sum(),split['seam'].sum())
        self.assertEqual(dense['regular'].sum(),len(split['uv']))
        field = np.zeros((32,32,1),np.float32)
        before,after = [streaming.replay(field,[row],tile=8,border=1)['frames'][0] for row in (split,dense)]
        for key in ('samples','unique_misses','fallback_samples','requested_mip'):
            self.assertEqual(before[key],after[key])

    def test_decoder_capture_leak_and_repeat_guard(self):
        error = dict(pixels=50,rmse=1.,predicted_vs_repeat=2.,mean_prior_rmse=3.,
                     repeat_rmse=1.5,bright_luma_rmse=.5,bright_luma_repeat=1.)
        audit = dict(inputs=dict(dna=DNA),folds=dict(first=dict(train=['a'],holdout=['b'],
                     cost=dict(weights_bytes=160),results=dict(b=dict(nose=error)))))
        frames = dict(a=dict(view='front'),b=dict(view='side'))
        result = streaming.heldout(audit,frames,dict(first=['view']))
        self.assertFalse(result['native_replacement'])
        self.assertFalse(result['folds']['first']['tests']['b']['nose']['within_repeat'])
        self.assertTrue(result['folds']['first']['tests']['b']['nose']['highlights_within_repeat'])
        frames['b']['view'] = frames['a']['view']
        with self.assertRaisesRegex(ValueError, 'Leaked'):
            streaming.heldout(audit,frames,dict(first=['view']))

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
        trace = dict(resident=control,virtual=virtual,budget_ms=16.,counter_scope='global',hardware='fixture')
        with self.assertRaisesRegex(ValueError,'face-scoped'):
            streaming.measured(trace)
        trace['counter_scope']='face'
        with self.assertRaisesRegex(ValueError,'native measurements'):
            streaming.measured(trace)
        for r in control+virtual:
            r['requested_mip']=0
        measured = streaming.measured(trace)
        self.assertTrue(measured['native_counter'])
        self.assertEqual(measured['pairs'][2]['served_mip'],1)
        self.assertEqual(measured['pairs'][2]['requested_mip'],0)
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



class HandRegistration(unittest.TestCase):
    def observation(self):
        pose = np.zeros((33,3))
        pose[15:17] = [[.2,.3,.85],[.85,.2,.9]]
        xy = np.array([[200.+i*5,300.+i*2] for i in range(21)])
        xyz = np.column_stack((np.arange(21)*.008,np.zeros((21,2))))
        return pose,[dict(confidence=.95,category='Left', turn=i%4,crop=('full' if i<4 else 'l35'),
                          xy=(xy+i*.3).tolist(),xyz=xyz.tolist()) for i in range(8)]

    def test_require_complete_repeated_hand_and_independent_wrist(self):
        import portrait_hands as hands
        pose,data=self.observation()
        seen=hands.select(data,pose,[1000,1000])
        self.assertIn(seen['l']['sample'],data)
        self.assertTrue(seen['l']['wrist_supported'])
        self.assertIn('holds',seen['r'])
        self.assertIn('holds',hands.select(data[:4],pose,[1000,1000])['l'])
        pose[15,0]-=.03
        self.assertFalse(hands.select(data,pose,[1000,1000])['l']['wrist_supported'])
        pose[16]=pose[15]
        self.assertIn('holds',hands.select(data,pose,[1000,1000])['l'])
        data[0]['xy'].pop()
        with self.assertRaises(ValueError):
            hands.select(data,pose,[1000,1000])

    def test_forearm_chain_keeps_elbow_and_holds_out_all_tips(self):
        import portrait_hands as hands
        pos = dict(upperarm_l=np.array([0.,-23.,100.]),lowerarm_l=np.array([0.,0.,100.]),
                   hand_l=np.array([25.,0.,100.]))
        identity=[0.,0.,0.,1.]
        bones={'hand_l':dict(xyzw=identity)}
        xyz=[pos['hand_l']]
        for i,k in enumerate(hands.DIGITS):
            prev='hand_l'
            for j in range(1,4):
                name=k+'_%02d_l'%j
                bones[name]=dict(parent=prev,xyzw=identity,xyz=[3.,0.,0.])
                pos[name]=np.array([29.+3*j,0.,(i-2)*2.+100.])
                xyz.append(pos[name])
                prev=name
            xyz.append(xyz[-1]+[2.3,0.,0.])
        xy=np.array([512.,512.])+1000*np.asarray(xyz)[:,:2]/np.asarray(xyz)[:,2:]
        view=dict(at=[0.,0.,0.],right=[1.,0.,0.],down=[0.,1.,0.],ahead=[0.,0.,1.],f=1000.,wh=[1024,1024])
        chosen=dict(sample=dict(xy=xy.tolist(),xyz=(np.array(xyz)*.01).tolist()),
                    radius_px=168.,worst_px=2.,wrist_supported=True)
        args=pos,{k:np.eye(3) for k in pos},bones,view,'l'
        result=hands.fit_arm(*args,chosen)
        self.assertEqual(len(result['tracks']),17)
        self.assertNotIn('upperarm_l',result['tracks'])
        self.assertLess(result['wrist_px'][1],1.e-6)
        for k in hands.TIPS:
            chosen['sample']['xy'][k][1]+=100
            chosen['sample']['xyz'][k][2]+=.01
        changed=hands.fit_arm(*args,chosen)
        self.assertEqual(result['tracks'],changed['tracks'])
        self.assertIn('held-out fingertip',changed['holds'])

    def test_private_release_not_reused_in_production(self):
        from unreal_portrait_render import hand_pose
        fitted = dict(source='one',body=True)
        tracks = {k:[0.,0.,0.,1.] for k in ('lowerarm_l','hand_l')}
        item = dict(tracks=tracks,holds=['native readback required'])
        evidence = dict(source='one',sides={'l':dict(release=item)})
        self.assertEqual(hand_pose(fitted,evidence),{})
        self.assertEqual(hand_pose(fitted,evidence,isolated_trial=True),tracks)
        with self.assertRaisesRegex(ValueError,'reference'):
            hand_pose(fitted,dict(evidence,source='two'),isolated_trial=True)
        item.update(holds=[],native_contacts_verified=True,registered=True)
        self.assertEqual(hand_pose(fitted,evidence),tracks)
        tracks['neck_01']=[0.,0.,0.,1.]
        with self.assertRaisesRegex(ValueError,'hand keys'):
            hand_pose(fitted,evidence)

    def test_skinning_uses_pose_and_rest_of_the_measured_body(self):
        import portrait_body_pose as pose
        import tempfile
        point=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype='<f4')
        with tempfile.TemporaryDirectory() as temp:
            files={}
            for name,data in [('points',point),('triangles',np.array([[0,1,2]],dtype='<i4')),
                              ('weights',np.array([[i,0,1] for i in range(3)],dtype='<f4'))]:
                (Path(temp)/('Body_'+name+'.bin')).write_bytes(data.tobytes())
                files[name]=sha256(data.tobytes()).hexdigest()
            root=dict(parent=None,xyz=[0.,0.,1.],xyzw=[0.,0.,0.,1.],scale=[1.]*3)
            sample=dict(name='Body',files=files,bones=dict(root=root),live=dict(root=[0.,0.,2.,*root['xyzw'],*root['scale']]))
            result=pose.posed(sample,temp,files['points'])
            np.testing.assert_array_equal(result[1],point+[0.,0.,1.])
            with self.assertRaises(ValueError):
                pose.posed(sample,temp,'b'*64)
            (Path(temp)/'Body_weights.bin').write_bytes(b'changed')
            with self.assertRaises(ValueError):pose.posed(sample,temp,files['points'])

    def test_open_forearm_rim_cannot_invert_a_distant_reach(self):
        import portrait_body_pose as pose
        samples=np.array([[.2,0.,.4],[2.,-7.,0.],[1.,1.,1.]])
        bones=np.array([[-1.,-1.,-1.],[1.,1.,1.]])
        result=pose.exterior_sign(samples,bones,np.array([-.05,-6.,-.001]))
        np.testing.assert_array_equal(result,[-.05,6.,-.001])

    def test_collar_follows_the_original_pairs_through_a_pose(self):
        import portrait_body_pose as pose
        body=np.array([[1.,0.,0.],[2.,0.,0.]])
        face=body.copy()
        match=pose.seam((face,face),(body,body),count=2)
        self.assertEqual(match['maximum_mm'],0.)
        # Nearest-neighbour reprojection on the posed surface would hide this swap.
        swap=pose.seam((face,face[::-1]),(body,body),count=2)
        self.assertAlmostEqual(swap['maximum_mm'],10.)
        self.assertEqual(swap['above_05_mm'],2)
        with self.assertRaises(ValueError):pose.seam((face,face),(body+3.,body),count=2)

    def test_rig_record_validation_precedes_skin_changes(self):
        import portrait_collar as collar
        import struct
        row=lambda tag,pos:struct.pack('>4sIII',tag,1,pos,5)
        header=b'DNA'+bytes(4)+struct.pack('>I',2)
        valid=header+row(b'defn',43)+row(b'geom',48)+bytes(10)
        self.assertEqual(collar._directory(valid)[b'geom'][1],48)
        bad=header+row(b'defn',43)+row(b'geom',47)+bytes(10)
        with self.assertRaises(ValueError):collar._directory(bad)
        with self.assertRaises(ValueError):collar._directory(valid[:-1])
        packed=collar._encode([5,12],[.75,.25])
        self.assertEqual(struct.unpack('>IffIHH',packed),(2,.75,.25,2,5,12))

    def test_native_standing_pose_keeps_new_rest_lengths(self):
        from unreal_portrait_assembly import standing_tracks
        import copy
        rest = [0.,0.,0.,1.]
        source={k:dict(parent='root',xyzw=rest,scale=[1.]*3,xyz=[0.,0.,1.]) for k in (
                'clavicle_l','clavicle_r','upperarm_l','upperarm_r','lowerarm_l','lowerarm_r',
                'hand_l','hand_r','index_01_l','neck_01','thigh_l')}
        recipient=copy.deepcopy(source)
        recipient['hand_l']['xyz'][2]=1.2
        controls={k:rest for k in source}
        tracks=standing_tracks(source,recipient,controls,digits={'index_01_l':rest})
        self.assertIn('index_01_l',tracks)
        self.assertNotIn('thigh_l',tracks)
        self.assertNotIn('neck_01',tracks)
        self.assertEqual(len(tracks),9)
        with self.assertRaises(ValueError):
            standing_tracks(source,recipient,controls,digits={'head':rest})
        recipient['hand_l']['scale'][0]=1.1
        with self.assertRaises(ValueError):
            standing_tracks(source,recipient,controls)

    def test_solver_history_is_replayed_on_a_fresh_copy(self):
        import portrait_body as body
        from types import SimpleNamespace
        settings = {k:1. for k in body.BASE_LOCKS}
        editor=SimpleNamespace(get_body_constraints=lambda *a:[SimpleNamespace(name=k,target_measurement=v)
                                                              for k,v in settings.items()])
        plan=dict(request=dict(sample=[0.,.75,1.5],locks=list(body.BASE_LOCKS)),
                  solve=dict(amount=1.1,clipped=False),targets={**settings,body.STYLE:1.1})
        with patch.object(body,'controls') as fn:
            body.replay(editor,object(),plan)
            self.assertEqual([x.args[-1] for x in fn.call_args_list],[.75,1.5,1.1])
            settings['Height']+=1
            with self.assertRaises(ValueError):
                body.replay(editor,object(),plan)
            self.assertEqual(fn.call_count,3)

    def test_all_collar_welds_and_non_collar_gains_survive_native_import(self):
        import portrait_body as body
        vertices=np.zeros((30455,3))
        vertices[:,0]=np.arange(len(vertices))*.1
        mesh=vertices[:24049].copy()
        mesh[92:,2]=1.
        meshes=[mesh]*8
        plan=dict(proof=dict(shift_cm=[0.]*3,matched=92,blend_cm=[.1,.5],
            lods=[dict(lod=i,head=len(mesh),fixed=len(mesh)-92,vertices=len(mesh)) for i in range(8)]),
            solve=dict(hip_cm=21.))
        def evaluate(active):
            return body.check_import(plan,meshes=[active]+meshes[1:],reference=meshes,registered=meshes,
                reconstructed=meshes,fitted_body=vertices,native_body=vertices,joint_spans=dict(thigh=21.))
        self.assertEqual(evaluate(mesh)['matched'],92)
        for i in (0,91,92,24048):
            moved=mesh.copy()
            moved[i,1]+=.0008
            with self.assertRaises(ValueError):evaluate(moved)
        self.assertEqual(body.surface_hash(mesh,len(mesh)),body.surface_hash(mesh.tolist(),len(mesh)))
        with self.assertRaises(ValueError):body.surface_hash(mesh,92)

    def test_arbitrary_skeleton_scales_are_not_converted_to_girth(self):
        import portrait_body as body
        valid = dict(holds=[],native_disagreement=[],apparel_components=1)
        evidence=dict(bilateral=dict(hip=dict(applied=1.04,reason='supported'),
                                     shoulder=dict(applied=1.)),views=[valid,valid])
        plan=body.request(evidence,direction='positive')
        self.assertNotIn('Hip',plan['locks'])
        measurements=[dict(amount=x,spans=dict(upperarm=39.,thigh=19.+.64*x)) for x in plan['sample']]
        self.assertAlmostEqual(body.estimate(plan,measurements)['amount'],.76/.64)
        measurements[1]['spans']['thigh']=17.
        self.assertIn('hold',body.estimate(plan,measurements))
        evidence['views'].pop()
        self.assertIsNone(body.request(evidence,direction='positive'))


if __name__ == '__main__':
    unittest.main()
