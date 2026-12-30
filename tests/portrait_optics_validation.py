"""Analytical and synthetic registered-eye regressions, independent of the editor."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_optics as op
import portrait_optics_nodes as nodes
import portrait_eye_cycle as cycle
import portrait_eye_surface as surface
import portrait_iris_relief as relief
import portrait_sampler as sampler
import portrait_transport as transport
import portrait_corner as corners
import portrait_iris_capture as capture


class IrisCapture(unittest.TestCase):
    def eye(self,side='L',index=0,shift=0.,scale=1.):
        axes = op.frame(0.)
        center = np.array([96.,96.])
        pitch = 6.
        radius = float(op.project(np.array([op.IRIS,0.]),axes)[0][0]*pitch)
        row = dict(index=index,camera_basis=axes.tolist(),cornea_origin_px=(center+[shift,0.]).tolist(),
                   radius_px=radius*scale,px_per_mm=pitch,glint_direction=[0.,0.,1.],
                   pupil=dict(status='resolved',pixel=center.tolist(),subpixel=True),
                   glint=dict(status='ambiguous'))
        points = np.zeros((478,2))
        idx,lids,_ = op.EYES[side]
        points[idx] = center
        points[idx+1:idx+5] = center+radius*scale*np.array([[1.,0.],[0.,-1.],[-1.,0.],[0.,1.]])
        points[list(lids)] = center+np.array([[-70,0],[-24,-16],[24,-16],[70,0],[24,21],[-24,21]])
        y,x = np.indices((192,192))
        image = np.full((192,192,3),178,np.uint8)
        image[np.hypot(x+.5-96,y+.5-96)<radius*scale] = [74,53,36]
        image[93:98,115:120] = 240
        return capture.camera(image,points,side,row)

    def test_sparse_projection_retains_sensor_identity_and_excludes_glints(self):
        eye = self.eye()
        support = np.ones((96,96),bool)
        layer = op.layers(96)
        donor = capture.extract(eye,layer['height'],support)
        self.assertGreater(len(donor['points']),100)
        self.assertGreater(donor['occluded'],0)
        self.assertGreater(donor['glare'],0)
        self.assertTrue(np.all(donor['rgb'][:,0]==74))
        result = capture.project(donor,eye)
        self.assertGreater(len(result['indices']),100)
        self.assertTrue(np.allclose(result['pixels'],donor['sensor'][result['indices']],atol=2.e-3))
        self.assertFalse(result['report']['independent'])
        self.assertTrue(result['report']['pupil']['within_half_pixel'])
        with self.assertRaises(ValueError):
            capture.project(donor,self.eye('R'))

    def test_no_target_scale_or_gaze_refit(self):
        donor = capture.extract(self.eye(scale=1.06),np.zeros((96,96)),np.ones((96,96),bool))
        target = self.eye(index=1,shift=2.1,scale=.89)
        result = capture.project(donor,target,donor_scale=True)['report']
        self.assertTrue(result['independent'])
        self.assertAlmostEqual(result['model_scale'],1.06,places=6)
        self.assertAlmostEqual(result['pupil']['error_px'][0],2.1,places=6)
        self.assertFalse(result['pupil']['within_half_pixel'])
        self.assertNotIn('error_px',result['glint'])
        self.assertGreater(result['radius_error_px'],3.)

    def test_missing_donor_holes_remain_empty(self):
        source = self.eye()
        donor = capture.extract(source,np.zeros((96,96)),np.zeros((96,96),bool))
        result = capture.project(donor,source)
        self.assertEqual(result['report']['unique_pixels'],0)
        self.assertFalse(result['report']['colour_supported'])


class MedialCorner(unittest.TestCase):
    def setUp(self):
        self.record = dict(status='measured',sensor_scale=1.,radius_px=36.,down=[0.,1.],
                           iris_center=[160.,96.],canthus_midpoint=[160.,96.],width_px=220.,
                           tracking={k+'_'+p:[x,96.+v] for k,v in [('top',-31.),('low',31.)]
                                     for x,p in [(116.,'left'),(160.,'mid'),(204.,'right')]})
        self.white = np.full((192,320,3),160,np.uint8)

    def test_bands_do_not_vote_across_opposing_changes_or_eyes(self):
        def sense(image,inner='left'):
            return corners.measure(image,self.record,inner=inner)
        target = self.white.copy()
        target[:,54:80] = [158,120,115]
        changed = target.copy()
        changed[:,82:94] = [155,112,103]
        a,b,c = sense(self.white),sense(target),sense(changed)
        out = corners.response(b,[a,a],[c,c],[a,a])
        self.assertEqual(out['bands'][0]['redness']['status'],'closer')
        self.assertEqual(out['bands'][2]['redness']['status'],'further')
        self.assertEqual(sense(changed,'right')['bands'],sense(self.white,'right')['bands'])
        with self.assertRaises(ValueError):
            corners.response(b,[a,a],[c,sense(target,'right')],[a,a])

    def test_hidden_inner_end_and_incomplete_repeats_are_not_evidence(self):
        record = dict(self.record,iris_center=[78.,96.])
        row = corners.measure(self.white,record,inner='left')
        self.assertEqual(row['bands'][0]['status'],'insufficient')
        with self.assertRaises(ValueError):
            corners.response(row,[row],[row,row],[row,row])


class SampledInputs(unittest.TestCase):
    def test_expanded_mip_is_not_a_valid_copy_even_when_repeated(self):
        from scipy.ndimage import map_coordinates
        random = np.random.default_rng(42)
        data = random.random((32,32,4),dtype=np.float32)
        for factor in (2,4,8,16):
            axis = (np.arange(32*factor)+.5)/factor-.5
            coords = np.meshgrid(axis,axis,indexing='ij')
            signal = np.stack([map_coordinates(c,coords,order=1,mode='grid-wrap')
                                for c in np.moveaxis(data,-1,0)],axis=-1).astype('f2')
            with self.subTest(factor=factor):
                matches = sampler.lattice(signal)
                self.assertIn(factor,{d['factor'] for d in matches})
                with self.assertRaises(ValueError):
                    sampler.verify(signal,signal,signal)

    def test_native_copy_must_preserve_alpha_and_repeat(self):
        original = np.random.default_rng(42).random((128,128,4),dtype=np.float32).astype('f2')
        self.assertTrue(sampler.verify(original,original,original)['copy_exact'])
        changed = original.copy()
        changed[11,22,3] = 0.
        with self.assertRaises(ValueError):
            sampler.verify(original,original,changed)
        with self.assertRaises(ValueError):
            sampler.verify(original,changed,original)
        with self.assertRaises(ValueError):
            sampler.verify(original,original,original,size=(1024,1024))

    def test_residency_is_deduplicated_and_expired_on_failure(self):
        class Texture:
            def __init__(self,name,fail=False):
                self.name = name
                self.fail = fail
                self.calls = []
            def get_path_name(self):
                return self.name
            def get_editor_property(self,key):
                return False
            def set_force_mip_levels_to_be_resident(self,seconds,mask):
                self.calls.append((seconds,mask))
                if self.fail:
                    raise ValueError('failed request')
        a,b = Texture('one'),Texture('two',True)
        with self.assertRaises(ValueError):
            sampler.request([a,a,b],7.)
        self.assertEqual(a.calls,[(7.,0),(-1.,0)])
        sampler.release(sampler.request([a,a],4.))
        self.assertEqual(a.calls[-2:],[(4.,0),(-1.,0)])

    def test_native_composition_keeps_globe_packing_and_visibility(self):
        shape = (128,128)
        values = np.random.default_rng(31).uniform(.35,.65,(*shape,4)).astype('f4')
        base = values.copy()
        base[...,2] = .96
        mask = np.ones(shape,dtype='f4')
        detail = np.zeros((*shape,3),dtype='f4')
        detail[...,2] = 1.
        surface = dict(support=mask,bent=detail,access=mask*.25)
        originals = {'bent':base}
        for side in 'LR':
            originals['wet.'+side] = values
            originals['vessel.'+side] = values
        maps,stats = sampler.compose(surface,originals,native=transport.native,sclera=op.sclera)
        self.assertEqual(set(maps),set(originals))
        self.assertTrue(np.all(maps['bent'][...,3]<=base[...,3]))
        for side in 'LR':
            self.assertGreater(stats[side]['vessel_texels'],0)
            self.assertTrue(np.array_equal(maps['vessel.'+side][...,[0,3]],values[...,[0,3]]))
            self.assertTrue(np.array_equal(maps['wet.'+side][...,2:],values[...,2:]))


class OpticalCycle(unittest.TestCase):
    def test_motion_needs_two_measured_positions_and_unchanged_prediction(self):
        fixed = dict(status='resolved',pixel=[10.,14.],predicted_px=[12.,14.],spread_px=.16)
        moved = dict(fixed,pixel=[16.,14.],predicted_px=[18.,14.])
        good = cycle.motion([fixed,fixed],[moved,moved])
        self.assertEqual(good['delta_px'],[6.,0.])
        self.assertTrue(good['within_half_pixel'])
        self.assertEqual(cycle.motion([fixed,fixed],[moved,{}])['status'],'unresolved')
        with self.assertRaises(ValueError):
            cycle.motion([fixed,fixed],[fixed,moved])

    def test_wet_edge_requires_two_stable_ridges_and_dry_control(self):
        dry = np.full((2,32,71,3),78,np.uint8)
        mask = np.ones(dry.shape[1:3],bool)
        lower = np.full(mask.shape[1],16.5)
        a = dry.copy()
        a[:,16,3:-3,:] = 220
        edge = cycle.wet_edge(a,dry,mask,lower)
        self.assertEqual(edge['status'],'isolated')
        self.assertEqual(edge['film']['doubled'],0)
        self.assertEqual(edge['film']['offset_px'],0.)
        self.assertEqual(cycle.wet_edge(a,a,mask,lower)['status'],'unresolved')
        a[:,22,3:-3,:] = 210
        self.assertGreater(cycle.wet_edge(a,dry,mask,lower)['film']['doubled'],40)
        a[1] = dry[1]
        self.assertEqual(cycle.wet_edge(a,dry,mask,lower)['repeat_disagreement'],1.)
        self.assertNotEqual(cycle.paired(a,dry,mask)['status'],'changed')

    def test_texture_transfer_rejects_occlusion_and_tracks_both_partitions(self):
        y,x = np.indices((176,176))
        sensor = (np.stack((x,y),axis=-1)-87.5)/9.
        def capture(yaw):
            xy,visible,_,_ = op.trace(sensor,yaw)
            radius = np.linalg.norm(xy,axis=-1)
            texture = 61.+19.*np.cos(8.*xy[...,0])+13.*np.sin(9.*xy[...,1])
            pair = np.broadcast_to(texture[None,:,:,None],(2,176,176,3)).astype(np.uint8)
            return pair,dict(camera_basis=op.frame(yaw),origin=[88.,88.],pitch=9.,
                             valid=visible&(radius<5.2)&(radius>1.3))
        a,p = capture(-19.)
        b,q = capture(18.)
        report = cycle.transfer(a,b,p,q)
        self.assertTrue(all(v['status']=='refracted' for v in report.values()))
        q['valid'][:] = False
        self.assertTrue(all(v['status']=='insufficient' for v in cycle.transfer(a,b,p,q).values()))


def reference():
    rgb = np.full((112,240,3),[176,121,99],np.uint8)
    points = np.zeros((478,2))
    y,x = np.mgrid[:112,:240]
    for side, cx, pigment in [('R',58.,[55,95,116]), ('L',182.,[119,89,55])]:
        i,lids,_ = op.EYES[side]
        points[i:i+5] = [cx,56]+np.array([[0,0],[22,0],[0,-22],[-22,0],[0,22]])
        points[list(lids)] = [cx,56]+np.array([[-46,0],[-21,-17],[21,-17],[46,0],[21,14],[-21,14]])
        local = (x-cx, y-56)
        radius = np.hypot(*local)
        rgb[(np.abs(local[0])<46) & (np.abs(local[1]) < 17)] = [190,182,174]
        rgb[(np.abs(local[0]) < 45) & (np.abs(local[1]) < 1)] = [190,120,112]
        rgb[radius < 22] = pigment
        rgb[radius < 8] = 4
        rgb[(x-cx-14)**2+(y-51)**2 < 6] = 255
    return rgb,points


class Optics(unittest.TestCase):
    def test_registered_basis_roll_separate_emitters(self):
        axes = np.eye(3)
        toward = np.array([3.,1.,16.])
        right = np.array([.92,.17,.1])
        key,point = np.array([-4.,1.,12.]),np.array([2.,-2.,12.])
        meta = op.registration(np.zeros(3),axes,toward,right,key,point)
        frame = np.array(meta['camera_basis'])
        np.testing.assert_allclose(frame[2],toward/np.linalg.norm(toward))
        np.testing.assert_allclose(frame@frame.T,np.eye(3),atol=1e-10)
        self.assertGreater(frame[0,1],.13)
        uv = np.array([[.2,-2.],[-1.,2.],[0.,0.]])
        rays,valid = op.project(uv,frame)
        hit,ok,_,_ = op.trace(rays,frame)
        self.assertTrue((valid & ok).all())
        np.testing.assert_allclose(hit,uv,atol=1e-6)
        a = op.glint(frame,meta['key_direction'])
        b = op.glint(frame,meta['glint_direction'])
        self.assertGreater(np.linalg.norm(a-b),1.)
        with self.assertRaises(ValueError):
            op.registration(np.zeros(3),-axes,toward,right,key)
        with self.assertRaises(ValueError):
            op.frame([0.,0.,-1.])

    def test_calibrated_reprojection_and_motion_guards(self):
        image,points = reference()
        def camera(x,offset):
            return dict(op.registration([0.,0.,0.],np.eye(3),[x,0.,20.],[1.,0.,0.],
                                        [1.,0.,4.],[-1.,-.2,4.]),
                        cornea_origin_px=[offset,56.5],px_per_mm=4.)
        first = {'L':camera(0.,182.5),'R':camera(0.,61.5)}
        second = {'L':camera(4.,182.5),'R':camera(-4.,61.5)}
        with tempfile.TemporaryDirectory() as d:
            data = op.bake(d,[(image,points,first),(image,points,second)],size=64)
            json.dumps(data,allow_nan=False)
            L,R = [data['eyes'][k]['views'] for k in ('L','R')]
            self.assertTrue(L[0]['pupil']['within_half_pixel'])
            self.assertFalse(R[0]['pupil']['within_half_pixel'])
            self.assertGreater(R[0]['gaze_error_widths'][0],0.)
            self.assertFalse(L[0]['glint']['within_half_pixel'])
            self.assertFalse(L[1]['yaw_assumed'])
            self.assertFalse(L[1]['key_assumed'])
            self.assertGreater(L[1]['yaw'],0.)
            self.assertLess(R[1]['yaw'],0.)
            self.assertEqual(L[0]['tear']['status'],'insufficient')
            with np.load(Path(d)/data['file']) as fields:
                self.assertFalse(np.array_equal(fields['L_parallax'],fields['L_view1_parallax']))
                np.testing.assert_array_equal(fields['L_iris_normal'],fields['L_view1_iris_normal'])

    def test_duplicate_glint_uncertain_pupil_and_lid_ridge(self):
        image,points = reference()
        y,x = np.mgrid[:112,:240]
        image[(x-168)**2+(y-51)**2 < 6] = 255
        fit = op._fit(image,points,'L',0.)
        marks = op._observations(fit,dict(pixel=[182.5,56.5],spread=3.,support=32))
        self.assertIsNone(marks['glint'])
        self.assertIsNone(marks['pupil'])
        self.assertEqual(marks['pupil_quality']['status'],'unstable')
        # A thin band follows two separate lower lid segments.
        image[69,159:205] = 255
        for i in range(139,160):
            image[round(55+(i-136)*14/25),i] = 255
        self.assertEqual(op._tear(fit)['status'],'ridge')

    def test_globe_layers_keep_native_packing_and_zero(self):
        color = np.full((96,96,4),.6,np.float32)
        color[:,48,0] += .2
        bump = np.full_like(color,.5)
        bump[...,2:] = [1.,.04]
        wet,vessels,report = op.sclera(color,bump)
        self.assertGreater(report['vessel_texels'],0)
        self.assertGreater(report['peak_slope'],0)
        np.testing.assert_array_equal(wet[...,2:],bump[...,2:])
        np.testing.assert_array_equal(vessels[...,::3],color[...,::3])
        off,base,_ = op.sclera(color,bump,moisture=0.,vessels=0.)
        np.testing.assert_array_equal(off,bump)
        np.testing.assert_array_equal(base,color)
        with self.assertRaises(ValueError):
            op.sclera(color,bump,vessels=2.)

    def test_inverse_refraction_roundtrip(self):
        points = np.random.default_rng(42).uniform(-3.,3.,(256,2))
        for yaw in (-32.,0.,32.):
            screen, valid = op.project(points,yaw)
            canonical,good,normals,rays = op.trace(screen,yaw)
            self.assertTrue((valid & good).all())
            np.testing.assert_allclose(canonical,points,atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(normals,axis=1),1.,atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(rays,axis=1),1.,atol=1e-6)
        with self.assertRaises(ValueError):
            op.frame(88.)

    def test_fixed_pupil_parallax_glint_and_shadow_sweep(self):
        first = op.layers(96,yaw=-25.,key=-56.)
        other = op.layers(96,yaw=25.,key=56.)
        rotated = op.layers(96,yaw=-25.,key=56.)
        self.assertTrue(first['shadow'].any())
        self.assertTrue(other['shadow'].any())
        self.assertFalse(np.array_equal(first['shadow'],rotated['shadow']))
        self.assertGreater(np.max(np.abs(first['parallax']-other['parallax'])),.01)
        np.testing.assert_array_equal(first['iris_normal'],other['iris_normal'])
        np.testing.assert_array_equal(first['cornea_normal'],rotated['cornea_normal'])
        np.testing.assert_array_equal(first['height'],other['height'])
        self.assertFalse(first['height'][42:54,42:54].any())
        self.assertLess(op.glint(0.,-27.)[0],0.)
        np.testing.assert_allclose(op.glint(0.,-27.),-op.glint(0.,27.))
        smooth = np.linalg.norm(np.diff(first['cornea_normal'][37:58,14:80],axis=1),axis=2)
        fibres = np.linalg.norm(np.diff(first['iris_normal'][37:58,14:80],axis=1),axis=2)
        self.assertLess(np.percentile(smooth,90),np.percentile(fibres,90)*.4)

    def test_registered_film_and_closure(self):
        image,points = reference()
        for side in ('R','L'):
            fit = op._fit(image,points,side,0.)
            full, partial, shut = [op.film(fit,128,q) for q in (0.,.5,1.)]
            self.assertGreater(full['wet_line'].max(),.5)
            self.assertGreater(full['vessels'].max(),.1)
            self.assertGreater(full['corner'].max(),.25)
            self.assertGreater(full['film_support'].sum(),partial['film_support'].sum())
            x = np.unravel_index(full['corner'].argmax(),(128,128))[1]
            self.assertEqual(x > 64,side=='R')
            for name in ('corner','wet_line','vessels','film_support'):
                self.assertFalse(shut[name].any())
                self.assertFalse(full[name][full['film_support']==0].any())
            self.assertFalse(shut['moisture_normal'][...,:2].any())

    def test_sparse_independent_capture_and_node_conversion(self):
        image,points = reference()
        with tempfile.TemporaryDirectory() as root:
            data = op.bake(root,[(image,points),(image,points)],size=80)
            json.dumps(data,allow_nan=False)
            path = Path(root)/data['file']
            with np.load(path,allow_pickle=False) as fields:
                for side in ('L','R'):
                    self.assertEqual(data['eyes'][side]['donor'],0)
                    view = data['eyes'][side]['views'][1]
                    np.testing.assert_allclose(view['pupil_px'],[0.,0.],atol=1e-5)
                    self.assertAlmostEqual(view['observed_rgb_error'],0.)
                    self.assertIsNone(view['glint_px'])
                    sample = fields[side+'_observed_srgb']
                    visible = fields[side+'_observed']
                    self.assertGreater(visible.sum(),64)
                    self.assertFalse(sample[~visible].any())
                    self.assertFalse(visible[31:49,31:49].any())
                    self.assertLess(sample.max(),.85)
                    packed = nodes.normal_pixels(path,side)
                    np.testing.assert_allclose(packed[...,1],.5-.5*fields[side+'_iris_normal'][::-1,:,1],
                                               atol=1e-6)
                    self.assertTrue((packed[...,3]==1).all())
                self.assertFalse(np.array_equal(fields['L_iris_normal'],fields['R_iris_normal']))
                self.assertFalse(np.array_equal(fields['L_observed_srgb'],fields['R_observed_srgb']))

    def test_unavailable_eye_never_copies_opposite_side(self):
        image,points = reference()
        points[list(op.EYES['L'][1]),1] = 56
        with tempfile.TemporaryDirectory() as root:
            result = op.bake(root,[(image,points)],size=64)
            self.assertIsNone(result['eyes']['L']['donor'])
            self.assertEqual(result['eyes']['R']['donor'],0)
            with self.assertRaises(ValueError):
                nodes.normal_pixels(Path(root)/result['file'],'L')

    def test_unsafe_normal_asset_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'normal.npz'
            np.savez(path,L_iris_normal=np.zeros((80,80,3),dtype=np.float32))
            with self.assertRaises(ValueError):
                nodes.normal_pixels(path,'L')


class EyeSurfaceTests(unittest.TestCase):
    def test_linear_vessels_preserve_packing_and_non_vascular_areas(self):
        source = np.full((1024, 1024, 4), .4, dtype='f4')
        source[..., 3] = .7
        with self.assertRaises(ValueError):
            surface.fine_vessels(source)
        source[:, 256:259, 0] += .07
        source[:, 380:383, 2] += .07
        changed = surface.fine_vessels(source)
        np.testing.assert_array_equal(changed[..., [0, 3]], source[..., [0, 3]])
        np.testing.assert_array_equal(changed[:, 267:], source[:, 267:])
        self.assertLess(float(changed[160, 257, 1]), .39)
        self.assertGreaterEqual(float(changed[..., 1].min()), .368 - 1.e-6)
        source[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            surface.fine_vessels(source)

    def setUp(self):
        class Eye:
            def __init__(self, side):
                self.content = [side, False]

            def get_texture_parameter_value(self, key):
                if key != 'Sclera Basecolor':
                    raise ValueError(key)
                return self.content

        self.eyes = {s:Eye(s) for s in 'LR'}
        self.fields = dict(version='a'*64, source='b'*64, installed=['vessel.L','vessel.R'],
                handles=[(m,'Sclera Basecolor',None,m.content) for m in self.eyes.values()])
        self.calls = []
        self.corrupt = False

    def apply_pair(self, left, right, proof='c'*64):
        def draw(target, texture, unused):
            self.calls.append(texture)
            target[:] = texture
            if self.corrupt and texture == ('R',True):
                target[1] = None

        return surface.transition(self.fields, self.eyes, dict(L=left,R=right),
                version='a'*64,manifest='b'*64,proof=proof,load=lambda s,f:(s,f),
                draw=draw,readback=lambda s,t,f:t==[s,f])

    def test_verified_eye_control_independent_and_reversible(self):
        self.apply_pair(True, False)
        self.apply_pair(True, False)
        self.assertEqual(self.calls,[('L',True)])
        self.assertEqual(self.fields['vessel_control']['enabled'],dict(L=True,R=False))
        with self.assertRaises(ValueError):
            self.apply_pair(False,True,proof='d'*64)
        self.apply_pair(False,True)
        self.assertEqual(self.calls[-2:],[('L',False),('R',True)])
        self.apply_pair(False,False)
        self.assertNotIn('vessel_control',self.fields)
        self.assertEqual(self.calls[-1],('R',False))

    def test_second_target_failure_rolls_both_back_and_rejects_foreign_data(self):
        self.corrupt = True
        with self.assertRaises(RuntimeError):
            self.apply_pair(True,True)
        self.assertEqual(self.calls[-2:],[('R',False),('L',False)])
        self.assertNotIn('vessel_control',self.fields)
        self.eyes['R'].content[1] = True
        with self.assertRaises(RuntimeError):
            self.apply_pair(True,False)
        with self.assertRaises(ValueError):
            self.apply_pair(1,False)


class IrisReliefTests(unittest.TestCase):
    def test_plane_does_not_repeat_refraction(self):
        height = np.zeros((96,96),dtype='f4')
        ray = [-.34,.1,.93]
        fields = relief.solve(height,ray,[([.72,.1,.67],1.)])
        self.assertFalse(fields['offset_mm'].any())
        self.assertFalse(fields['occlusion'].any())
        test = np.random.default_rng(42).random((111,111,4),dtype=np.float32)
        p,n = relief.sample(test,test[...,:3],fields)
        np.testing.assert_array_equal(p,test)
        np.testing.assert_array_equal(n,test[...,:3])

    def test_light_independent_offset_and_view_independent_shadows(self):
        h = op.layers(128)['height']
        left,right = [-.4,0.,.92],[.4,0.,.92]
        grazing = [([.99,0.,.14],1.)]
        a = relief.solve(h,left,grazing)
        b = relief.solve(h,right,grazing)
        c = relief.solve(h,left,[([0.,0.,1.],1.)])
        self.assertGreater(float(np.max(abs(a['offset_mm']-b['offset_mm']))),.005)
        np.testing.assert_array_equal(a['offset_mm'],c['offset_mm'])
        np.testing.assert_array_equal(a['occlusion'],b['occlusion'])
        self.assertGreater(int(np.count_nonzero(a['occlusion'])),0)
        self.assertFalse(c['occlusion'].any())
        test = np.random.default_rng(37).random((128,128,4),dtype=np.float32)
        p,n = relief.sample(test,test,a)
        np.testing.assert_array_equal(p[...,3],test[...,3])
        np.testing.assert_array_equal(n[...,3],test[...,3])
        np.testing.assert_array_equal(n[...,[0,2]],p[...,[0,2]])
        self.assertTrue(np.all(p[...,1]<=n[...,1]))
        self.assertTrue(np.any(p[...,1]<n[...,1]))
        p,n = relief.sample(test,test,a,displacement=False)
        np.testing.assert_array_equal(test,n)
        np.testing.assert_array_equal(test[...,[0,2,3]],p[...,[0,2,3]])

    def test_mirrored_uv_and_invalid_emitter(self):
        u,v = np.meshgrid(np.linspace(-.15,.15,9),np.linspace(-.15,.15,9))
        q = np.stack((u.ravel(),v.ravel()),axis=1)
        xyz = np.column_stack((q*[3.,-3.],np.sqrt(1.2**2-9.*(q*q).sum(1))))
        frame = relief.register(xyz,q+.5,[0.,0.,0.])
        np.testing.assert_allclose(frame,np.diag([1.,-1.,1.]),atol=1.e-6)
        lights = relief.rectangle([0.]*3,frame,[18.,-35.,80.],[0.]*3,30.,50.)
        self.assertEqual(len(lights),9)
        self.assertGreater(lights[4][0][1],0.)
        with self.assertRaises(ValueError):
            relief.solve(np.zeros((64,64)),[0.,0.,1.],[])
        with self.assertRaises(ValueError):
            relief.register(xyz,q*0.+.5,[0.]*3)


if __name__=='__main__':
    unittest.main()
