"""Check identity reuse, per-view locks and portable fitted cosmetics."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'create_metahuman'))
import portrait_makeup as mu
import portrait_pigment as pigment
import portrait_pipeline as pipeline
import portrait_dna_writer as writer
import portrait_measurements as measurements
from unreal_portrait_render import refresh_face


def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()


class FitStage(unittest.TestCase):
    def test_registration_respects_neck_and_keeps_projection_centre(self):
        camera = dict(role='profile',at=[0,5,0],right=[1,0,0],down=[0,0,-1],ahead=[0,-1,0],
                      focal=3520.,f=1760.,centre=[256.,256.])
        anchors = dict(tip=dict(error_px=[0.,0.],sigma_px=3.),
                       ear=dict(error_px=[0.,0.],sigma_px=8.))
        prior = dict(camera=camera,anchors=anchors,registration_supported=True,mirrored_input=False)
        observations = dict(tip=[311.,244.],ear=[154.,296.])
        rows = [dict(y=y,reference=312.,control=312.1,repeat=312.15,
                     candidate=315.,again=315.05) for y in (414.,423.)]
        args = [prior,observations,rows,camera]
        result = pipeline.neck_registration(*args)
        new = result['candidate']
        check = result['registration']
        for k in ('at','focal','f'):
            self.assertEqual(camera[k],new[k])
        self.assertAlmostEqual(check['anchors']['tip']['radial_px'],0.)
        self.assertLess(check['worst_constraint_delta_px'],.25)
        self.assertFalse(check['contour_approved'])
        self.assertFalse('angles' in camera)
        self.assertNotEqual(camera['down'],new['down'])
        with self.assertRaisesRegex(ValueError,'bounded'):
            pipeline.neck_registration(*args,maximum_deg=.45)
        for option in (dict(again=290.),dict(y=414.),dict(control=float('nan'))):
            with self.assertRaises(ValueError):
                pipeline.neck_registration(prior,observations,[rows[0],dict(rows[1],**option)],camera)

    def test_hidden_and_malformed_eyes_do_not_supply_pigment(self):
        from PIL import Image
        frame = Image.new('RGB',(128,128))
        self.assertEqual(pigment.observe(frame,np.zeros((478,2)))['status'],'held')
        self.assertEqual(pigment.observe(frame,np.zeros((68,2)))['status'],'held')
        with self.assertRaises(ValueError):
            pigment.native_curves(np.zeros((400,2)),{})
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'signed.exr'
            data = np.full((16,16,3),[-.1,.07,.35],dtype=float)
            pigment.field_file(target,data)
            self.assertEqual(target.read_bytes()[:4],bytes.fromhex('762f3101'))
            data[0,0,1] = np.nan
            with self.assertRaises(ValueError):
                pigment.field_file(target,data)

    def test_eye_capture_refresh_preserves_reordered_overrides(self):
        class Engine:
            class MaterialInstanceDynamic:
                pass
        class Head:
            def __init__(self):
                self.values=[Engine.MaterialInstanceDynamic(),None,Engine.MaterialInstanceDynamic()]
                self.log=[]
            def get_material_slot_names(self):
                return ['eyeRight_shader_shader','head_shader_shader','eyeLeft_shader_shader']
            def get_material(self,i):
                return self.values[i]
            def get_editor_property(self,key):
                assert key=='override_materials'
                return self.values
            def set_material(self,i,value):
                self.values[i]=value
                self.log.append(i)
        f=Head()
        before=list(f.values)
        self.assertTrue(refresh_face(Engine,f))
        self.assertEqual(f.values,before)
        self.assertEqual(f.log,[2,2])
        f.values.pop()
        self.assertFalse(refresh_face(Engine,f))
        self.assertEqual(f.log,[2,2])

    def test_cross_stream_timing(self):
        src = b'Application,ProcessID,SwapChainAddress,MsBetweenPresents,MsGPUTime\n'
        src += b'UnrealEditor.exe,75,A,9,7\nUnrealEditor.exe,75,B,32,14\n'
        src += b'UnrealEditor.exe,75,A,11,8\nUnrealEditor.exe,75,B,36,NA\n'
        a,b = measurements.present_trace(src,75,budget_ms=33.)['streams']
        self.assertEqual(a['metrics']['gpu_ms']['maximum'],8.)
        self.assertEqual(b['unavailable']['gpu_ms'],[1])
        self.assertNotIn('gpu_ms',b['metrics'])
        self.assertEqual(b['missed_budget'],[1])
        with self.assertRaises(ValueError):
            measurements.present_trace(src,74,budget_ms=33.)

    def test_visibility_uses_both_exposures(self):
        p=np.full((478,2),128.)
        p[33,0],p[263,0]=48.,205.
        frame=np.full((256,256),117,np.uint8)
        pair=[frame,frame,frame-3,frame-3]
        row=measurements.visibility_regions(pair,p)['regions']['nose']
        self.assertEqual(row['darker'],row['pixels'])
        pair[3]=frame
        self.assertEqual(measurements.visibility_regions(pair,p)['regions']['nose']['darker'],0)

    def test_patch_layout_limits(self):
        layout = [22.]
        for k in range(22):
            n = 54 + int(k < 10)
            layout.extend([1.,0.,0.,0.,1.,0.,0.,0.,n]+[0.]*n)
        base = np.array(layout)
        indices,groups = writer.columns(base)
        self.assertEqual(len(indices),22*27)
        self.assertEqual((groups == 'position').sum(),22*3)
        self.assertEqual(indices[:4].tolist(),[6,7,8,10])
        for column, v in [(0,21.), (1, np.nan), (5,0.), (9,0.), (9,1400.)]:
            invalid = base.copy()
            invalid[column] = v
            with self.assertRaises(ValueError):
                writer.columns(invalid)

    def test_rounding_is_not_a_new_fit(self):
        columns = np.array([3,5])
        base = np.zeros(7)
        solver = dict(basis='a',method='b',revision=1,columns=2,vertices=3,target=4)
        old = dict(solver=solver,coefficients={'3':.12,'5':-.3})
        def reuse(step,prior=old):
            return writer.reusable_step(base,base,columns,np.array(['position','shape']),
                                        np.array(step),solver,prior)
        self.assertEqual(reuse([.12+1.e-10,-.3])[0].tolist(),[.12,-.3])
        self.assertIsNone(reuse([.12,-.3000002]))
        self.assertIsNone(reuse([.12,-.3],dict(old,solver=dict(solver,target=5))))
        self.assertIsNone(reuse([.12,-.3],dict(old,coefficients={'4':0.})))
        self.assertIsNone(reuse([.12,-.3],None))
        self.assertIsNone(reuse([.12,np.nan]))

    def test_profile_only(self):
        camera = {'role':'profile'}
        row = {k:[.1,0.,0.] for k in pipeline.THROAT}
        locked = sorted(row)[0]
        changed = dict(row)
        changed.update({k:[.04,0.,0.] for k in pipeline.SUPPORT})
        support = dict(absolute=True,neutral=dict(passed=True),mesh=dict(tested=True,min_normal_cosine=.99),
                       collar_motion_mm=0,added_controls=sorted(pipeline.SUPPORT),replacement=changed,
                       frozen=[locked],retraced_gain_px=[1.,.7,.6])
        profile = dict(camera=digest(camera),trial=dict(additional_skin_support=support))
        fit = dict(correctives=dict(side_projections=dict(profile=profile)))
        self.assertEqual(pipeline.profile_trial(fit,camera,row),changed)
        self.assertFalse(pipeline.SUPPORT.intersection(row))
        with self.assertRaises(ValueError):
            pipeline.profile_trial(fit,dict(camera,yaw=2),row)
        support['replacement'][locked] = [.13,0.,0.]
        with self.assertRaises(ValueError):
            pipeline.profile_trial(fit,camera,row)

    def test_cheek_isolated_from_other_poses(self):
        joint = 'FACIAL_R_12IPV_CheekL2'
        row = dict(dna='a',view=dict(role='main'),joint_offsets={joint:[.04,0.,0.]})
        one = dict(status='trial_only',units='cm delta',tag='cheek.R',staged_row=digest(row),
                   check=dict(improved=True,blocked=[]),mesh=dict(tested=True),
                   joint_offsets={joint:[.04,0.,0.]})
        checked = dict(main_0=dict(optical=dict(cheek_trial=dict(R=one))))
        fit = dict(dna='a',correctives=dict(registered=checked))
        result = pipeline.cheek_trial(fit,row,0,'R')
        self.assertEqual(result[joint],[.08,0.,0.])
        with self.assertRaises(ValueError):
            pipeline.cheek_trial(fit,dict(row,joint_offsets=result),0,'R')
        for change in [{},{'FACIAL_L_12IPV_CheekL2':[.05,0.,0.]},{joint:[.14,0.,0.]}]:
            one['joint_offsets'] = change
            with self.assertRaises(ValueError):
                pipeline.cheek_trial(fit,row,0,'R')

    def test_no_lid_average_or_wrong_camera(self):
        def sample(low, top=-.18):
            arc = dict(top=top,low=low,gap=low-top)
            return dict(status='measured',arcs={k:dict(arc) for k in ('left','center','right')},width_px=260.)
        records = {k:dict(L=sample(v),R=sample(v)) for k,v in
                   [('reference',.19),('control',.13),('repeat',.129)]}
        records['reference']['R']['arcs']['left'] = dict(top=-.18,low=.08,gap=.26)
        trials = pipeline.lid_proposal(records)
        self.assertEqual(trials['L']['status'],'trial_only')
        self.assertEqual(trials['R']['status'],'held')
        row = dict(raw=dict(eyeLowerLidUpL=.08,eyeUpperLidUpR=.2),dna='d')
        view = dict(index=1,frames=dict(reference='r',control='f'*64,repeat='e'*64),
                    staged_row=digest(row),measurements=records,lids=trials)
        proof = dict(dna='d',version='v',views=dict(support=view),gate=2048)
        fit = dict(dna='d',materials=dict(version='v',inputs=dict(photos=['x','r'])))
        result = pipeline.lid_trial(fit,row,1,proof)
        self.assertEqual(result['eyeUpperLidUpR'],.2)
        self.assertEqual(result['eyeLowerLidUpL'],0.)
        self.assertNotIn('eyeLowerLidDownR',result)
        self.assertEqual(result['eyeLowerLidDownL'],.24)
        with self.assertRaises(ValueError):
            pipeline.lid_trial(fit,row,0,proof)
        with self.assertRaises(ValueError):
            pipeline.lid_trial(fit,dict(row,raw=result),1,proof)
        records['repeat']['L'] = sample(.21)
        with self.assertRaises(ValueError):
            pipeline.lid_trial(fit,row,1,proof)
        self.assertEqual(pipeline.lid_proposal(records)['L']['status'],'held')

    def test_side_specific_makeup_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = dict(schema='native-makeup-v4',regions={})
            fitted = {}
            for k,v in [('lipUpper',3),('linerL',3),('lowerR',4)]:
                target = root/f'v{v}'/(k+'.exr')
                target.parent.mkdir(exist_ok=True)
                payload = k.encode()
                target.write_bytes(payload)
                sha = hashlib.sha256(payload).hexdigest()
                fitted[k] = (sha,.6)
                plan['regions'][k] = dict(sha256=sha)
            recipe = mu.recipe(root,plan,fitted,native_mesh='a'*64)
            self.assertEqual(mu.fields(root,recipe)['lowerR'],target)
            self.assertEqual(mu.adjust({'lipUpper':.6,'linerL':.8},{'lips':.5,'liner':0.}),{'lipUpper':.3})
            for bad in [dict(lips=1.1),dict(sweep=0.),dict(lower=float('nan'))]:
                with self.assertRaises(ValueError):
                    mu.adjust({},bad)
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                mu.fields(root,recipe)
            recipe['layers']['lowerR']['file'] = '../other.exr'
            with self.assertRaises(ValueError):
                mu.fields(root,recipe)


if __name__ == '__main__':
    unittest.main()
