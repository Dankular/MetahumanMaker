"""Numerical and worker-facing portrait field tests. No renderer is required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_fields as fields
import portrait_fields_strain as strain
import portrait_skin as skin
import portrait_transport as transport
import portrait_lobes as lobes


class DirectionalLip(unittest.TestCase):
    def test_native_signed_layer_is_axial_bounded_and_reversible(self):
        y,x = np.indices((64,96))
        keep = (x>14).astype(np.float32)
        old = np.zeros(x.shape+(3,),np.float32)
        old[...,2] = .0123
        old[...,:2] = .005
        combined = np.full(x.shape+(4,),.5,np.float32)
        combined[...,0] += .035*np.cos(x*1.6)
        combined[...,1] += .031*np.sin(y*1.7)
        axis = np.stack((np.ones_like(keep),keep*0.,.21*keep),axis=2)
        layers = dict(tangent=axis,lip_outer=(y>38)*keep,lip_wet=(y<23)*keep,support=keep)
        before = old.copy()
        result = lobes.native_lipline(layers,combined,old)
        np.testing.assert_array_equal(old,before)
        np.testing.assert_array_equal(result[...,2],old[...,2])
        np.testing.assert_array_equal(result[23:39],old[23:39])
        np.testing.assert_array_equal(result[:,:15],old[:,:15])
        enabled = (x>14)&((y>38)|(y<23))
        raw = combined[enabled,:2]-.5
        trial = raw+(result[enabled,:2]-old[enabled,:2])
        gain = np.linalg.norm(trial,axis=0)/np.linalg.norm(raw,axis=0)
        self.assertLess(float(gain[0]),.95)
        self.assertGreater(float(gain[1]),1.05)
        axis[...,:2] *= -1.
        np.testing.assert_array_equal(lobes.native_lipline(layers,combined,old),result)
        np.testing.assert_array_equal(lobes.native_lipline(layers,combined,old,strength=0.),old)
        axis[3,25,0] = 0.
        with self.assertRaises(ValueError):
            lobes.native_lipline(layers,combined,old)

    def test_pose_axes_require_pose_specific_measured_strain(self):
        y,x = np.indices((64,96))
        weight = np.ones_like(x,np.float32)
        height = np.random.default_rng(31).standard_normal(x.shape).astype('f')*.015
        strain = np.zeros(x.shape+(3,),np.float32)
        data = dict(support=weight.copy(),cosmetic=weight)
        data['support'][:,15:20] = 0.
        a = lobes.pose_axis(data,height,strain,weight)
        strain[...,0] = .12
        strain[...,1] = -.11
        b = lobes.pose_axis(data,height,strain,weight)
        self.assertEqual(float(np.max(b[:,15:20,2])),0.)
        self.assertGreater(int(np.sum(np.abs(a[...,2]-b[...,2])>.002)),100)
        with self.assertRaises(ValueError):
            lobes.pose_axis(data,height,strain[:,:-1],weight)

    def test_registered_without_highlight_is_held_even_if_diffuse_sign_passes(self):
        row = dict(samples=512,agreement=.97,shifted=.53,visible=['left'],
                   signed=dict(lambert=['sweep'],half_vector=['left','sweep']))
        rows = {p:{f'lip_{band}_{s}':row.copy() for s in 'LR' for band in ('outer','wet')}
                for p in ('neutral','smile')}
        self.assertEqual(lobes.decision(rows,clean=True,restored=True)['status'],'review')
        self.assertEqual(lobes.decision(rows,clean=False,restored=True)['status'],'hold')
        self.assertEqual(lobes.decision(rows,clean=True,restored=False)['status'],'hold')
        rows['smile']['lip_outer_L']['signed'] = dict(lambert=['left','sweep'])
        rows['neutral']['lip_wet_R']['shifted'] = .92
        result = lobes.decision(rows,clean=True,restored=True)
        self.assertEqual(result['status'],'hold')
        self.assertEqual(result['unregistered'],['neutral.lip_wet_R'])
        self.assertEqual(result['unresolved_highlights'],['smile.lip_outer_L'])
        self.assertFalse(result['applied'])


class Surface(unittest.TestCase):
    def test_native_bend_preserves_authored_visibility_and_protection(self):
        support = np.ones((8,16),np.float32)
        support[:2] = 0.
        original = np.tile(np.array([.8,.5,.9,.45],np.float32),(8,16,1))
        normal = np.tile(np.array([0.,0.,1.],np.float32),(8,16,1))
        data = dict(bent=normal,access=np.ones_like(support),support=support)
        np.testing.assert_array_equal(transport.native(data,original),original)
        normal[:] = [0.,.6,.8]
        data['access'][:,4:8] = .25
        out = transport.native(data,original)
        np.testing.assert_array_equal(out[:2],original[:2])
        np.testing.assert_allclose(out[3,0], [.74,.8,.82,.45],atol=1.e-6)
        np.testing.assert_allclose(out[3,4], [.74,.8,.82,.25],atol=1.e-6)
        np.testing.assert_allclose(np.linalg.norm(out[...,:3]*2-1,axis=-1),1.,atol=1.e-6)
        self.assertTrue((out[...,3]<=original[...,3]).all())
        normal[3,5,2] = -.8
        with self.assertRaises(ValueError):
            transport.native(data,original)

    def test_direction_is_axial_and_sss_limit_uses_same_world_units(self):
        weight = np.ones((8,14),np.float32)
        tangent = np.stack((weight,weight,.22*weight),axis=2)
        data = dict(tangent=tangent,support=weight,confidence=weight.copy(),
                    curvature=weight*0.,thickness=weight*.4)
        data['thickness'][:,2] = .02
        data['curvature'][:,3] = 20.
        data['confidence'][:,4] = .5
        data['thickness'][:,4] = .001
        weight[:,5] = 0.
        data['thickness'][:,5] = .001
        a = transport.principled(data,.05,[1.,.35,.2])
        np.testing.assert_allclose(a[0,0],[.5,0.,.22,1.],atol=1e-6)
        np.testing.assert_allclose(a[0,2:6,3],[.2,.5,1.,1.],atol=1e-6)
        self.assertEqual(a[0,5,2],0.)
        tangent[...,:2] *= -1.
        data['thickness'] *= 10.
        data['curvature'] /= 10.
        b = transport.principled(data,.5,[1.,.35,.2])
        np.testing.assert_allclose(a,b,atol=1.e-6)
        neutral = transport.principled(data,0.,[1.,.35,.2])
        self.assertTrue((neutral[...,3]==1.).all())
        with self.assertRaises(ValueError):
            transport.principled(data,-1.,[1.,1.,1.])

    def test_isolated_direct_and_indirect(self):
        h = np.zeros((32,48),np.float32)
        h[10:20,16] = .8
        mask = np.ones_like(h)
        bent, ao, horizon = fields.visibility(h,mask)
        self.assertLess(float(bent[15,15,0]),0.)
        self.assertLess(float(ao[15,15]),1.)
        key = fields.direct_visibility(horizon,[1.,0.,.2])
        opposite = fields.direct_visibility(horizon,[-1.,0.,.2])
        self.assertEqual(key[15,15],0.)
        self.assertEqual(opposite[15,15],1.)
        self.assertGreater(opposite[15,15],ao[15,15])
        mask[:,16] = 0.
        h[:,0] = 1.
        _,ao,_ = fields.visibility(h,mask)
        self.assertEqual(float(ao[15,15]),1.)
        self.assertEqual(float(ao[15,-1]),1.)
        np.testing.assert_allclose(np.linalg.norm(bent,axis=2),1.,atol=2e-6)

    def test_open_shell_has_no_calibrated_thickness(self):
        points = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[0,0,0]],float)
        tri = np.array([[i,(i+1)%4,4] for i in range(4)])
        shape, method = fields.shape_vertices(points,tri)
        self.assertFalse(shape.any())
        if method=='unavailable':
            self.skipTest('Optional libigl ray module unavailable')
        lower = points.copy()
        lower[:,2] = -.12
        full = np.vstack((points,lower))
        shape,_ = fields.shape_vertices(full,np.vstack((tri,tri[:,::-1]+5)))
        np.testing.assert_allclose(shape[[4,9],1],.12,rtol=1e-5)
        self.assertTrue((shape[[4,9],2] >= .6).all())

    def test_transport_uses_held_out_linear_samples_and_preserves_sides(self):
        y,x = np.indices((64,64))
        k, d = (x-32)/100., y/20.+.2
        shape = np.stack((k,d,np.ones_like(d)),-1)
        support = {'left':x < 32,'right':x >= 32}
        intensity = .3+.15*d
        control = dict(uniform=intensity,repeat=intensity,heldout=(x+2*y)%5==0)
        observed = intensity*(1.+.11*k-.025*d)
        probes = dict(front=dict(control,test=observed), back=dict(control,test=intensity))
        report = fields.transport(shape,support,probes)
        for side in support:
            row = report[side]['front']
            self.assertEqual(row['status'],'resolved')
            self.assertAlmostEqual(row['curvature'],.11)
            self.assertAlmostEqual(row['shell'],-.025)
            self.assertEqual(report[side]['back']['status'],'hold')
        observed[control['heldout'] & support['left']] = intensity[control['heldout'] & support['left']]
        changed = fields.transport(shape,support,probes)
        self.assertEqual(changed['left']['front']['status'],'hold')
        self.assertEqual(changed['right']['front'],report['right']['front'])

    def test_directional_lip_grooves_and_release(self):
        y,x = np.indices((64,64))
        fine = .05*np.sin(.9*x)
        masks = (np.hypot((x-32)/25.,(y-32)/9.) < 1.).astype(np.float32)
        data = fields.lip_layers(masks,fine)
        self.assertGreater(data['lip_wet'].max(),.8)
        self.assertGreater(data['lip_outer'].max(),.8)
        self.assertFalse((data['lip_wet']*data['lip_outer']).any())
        tensor = np.zeros(x.shape+(3,),np.float32)
        axis = fields.direction(fine,tensor,masks)
        self.assertGreater(abs(axis[30,30,1]),.98)
        parallel = fields.directional_lobe(axis,[0.,.5,1.])
        across = fields.directional_lobe(axis,[.5,0.,1.])
        self.assertGreater(abs(parallel[30,30]-across[30,30]),.01)
        tensor[...,0] = .17
        self.assertGreater(fields.direction(fine,tensor,masks)[3,3,2],.2)
        self.assertEqual(axis[3,3,2],0.)

    def test_mirrored_shear_and_registered_detail(self):
        y,x = np.indices((80,80))
        texture = np.random.default_rng(122).standard_normal(x.shape).astype('f')*.015
        roots = .002*np.sin(1.5*y)*np.sin(x*1.6)
        tensor = np.zeros(x.shape+(3,),np.float32)
        tensor[...,0],tensor[...,1] = .11,-.11
        support = skin.support(np.ones(x.shape,np.int32))
        mask = {'cheek':support}
        delta = skin.directional(texture,tensor,support)
        maps,scores = strain.assess(texture,texture+delta,roots,tensor,support,mask)
        for sign in ('compression','stretch'):
            self.assertEqual(scores['combined']['cheek'][sign]['status'],'expected')
        np.testing.assert_allclose(maps['strain_combined'],maps['strain_pores']+maps['strain_roots'],atol=1e-7)
        np.testing.assert_allclose(delta[:,::-1],skin.directional(texture[:,::-1],tensor,support),atol=1e-7)
        # Simulated independent perturbation plus a deliberately slipping second view.
        random = np.random.default_rng(873)
        measured = maps['strain_combined']+random.normal(0.,1e-6,maps['strain_combined'].shape)
        def record(change):
            return dict(combined=dict(change=change,repeat=change+1e-7,release=change*0))
        _, report = strain.assess(texture,texture+delta,roots,tensor,support,mask,
                                dict(first=record(measured),second=record(np.roll(measured,1,axis=1))))
        row = report['combined']['cheek']['stretch']['measured']
        self.assertEqual(row['first']['status'],'registered')
        self.assertEqual(row['second']['status'],'hold')
        released = skin.directional(texture,tensor*0,support)
        self.assertFalse(released.any())

    def test_protected_worker_bake(self):
        points = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],np.float32)
        tri = np.array([[0,1,2],[0,2,3]])
        weights = np.zeros((4,len(skin.REGIONS)),np.float32)
        weights[:,skin.REGIONS.index('cheek')] = 1.
        geometry = (points,tri,points[tri,:2],weights,points)
        controls = dict(seed=1,strain=True,detail=.8,melanin=0.,haemoglobin=0.)
        shape = (96,144)
        mask = np.ones(shape,np.float32)
        protect = mask*0
        protect[:,:40] = 1.
        height = np.zeros_like(mask)
        with tempfile.TemporaryDirectory() as d:
            maps,report = skin.bake(np.ones(shape+(3,),np.float32),height,geometry,controls,
                                    mask,mask,protect,directory=Path(d))
            json.dumps(report,allow_nan=False)
            with np.load(Path(d)/report['fields']['file'],allow_pickle=False) as data:
                self.assertEqual(data['horizon'].shape,shape+(8,))
                self.assertFalse(data['support'][:,:40].any())
                self.assertFalse(data['strain_roots'].any())
                self.assertTrue(np.isfinite(data['tangent']).all())
            self.assertFalse(height[:,:40].any())
            self.assertTrue(height[:,50:].any())
            roughness = mask*.54
            skin.finish_maps(roughness,mask*.5,maps)
            np.testing.assert_allclose(roughness[:,:40],.54)


if __name__=='__main__':
    unittest.main()
