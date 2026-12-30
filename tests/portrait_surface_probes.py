"""Numerical sensor and independent material control regressions."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('surface_probe_worker',
    Path(__file__).resolve().parents[1]/'create_metahuman/portrait_surface_probes.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)
signal_spec = importlib.util.spec_from_file_location('surface_probe_signal',
    Path(__file__).resolve().parents[1]/'create_metahuman/portrait_surface_signal.py')
sig = importlib.util.module_from_spec(signal_spec)
signal_spec.loader.exec_module(sig)


class SurfaceProbes(unittest.TestCase):
    def test_signed_field_with_dark_and_repeats(self):
        xy = np.indices((48,64)).reshape(2,-1).T
        x = np.full((2,len(xy),3),.75)
        dark = np.full_like(x,.08)
        change = np.linspace(.5,.8,len(xy))
        y = np.broadcast_to(change[None,:,None],x.shape)
        expected = sig.power_change(x[0,:,0],change,1.)
        result = sig.signed(x+dark,y+dark,xy,expected,black=dark)
        self.assertEqual(result['status'],'positive')
        for item in result['partitions']:
            np.testing.assert_allclose(item['gains'],np.ones(4))
        self.assertEqual(sig.signed(x,y,xy,-expected)['status'],'negative')
        self.assertEqual(sig.signed(x,y,xy,expected,black=x)['status'],'insufficient')
        unstable = y.copy()
        unstable[1] = x[1]
        self.assertNotEqual(sig.signed(x,unstable,xy,expected)['status'],'positive')
        self.assertRaises(ValueError,sig.signed,x,y,xy*0,expected)

    def test_independent_direction(self):
        xy = np.indices((48,64)).reshape(2,-1).T
        field = np.random.default_rng(42).uniform(-.03,.03,(len(xy),3))
        d = field@[.74,.61,-.3]
        x = np.ones((2,len(xy),3))
        y = x*((2.+d)/(2.-d))[None,:,None]
        result = sig.signed(x,y,xy,field)
        self.assertEqual(result['status'],'positive')
        self.assertEqual(result['projection'],'held_out')
        for item in result['partitions']:
            np.testing.assert_allclose(item['train_weights'],[.74,.61,-.3])
        even = (xy//8).sum(1)%2==0
        y[:,even] = 1.
        self.assertNotEqual(sig.signed(x,y,xy,field)['status'],'positive')

    def test_flag_isolation(self):
        studio = SimpleNamespace(EngineShowFlagsSetting=SimpleNamespace)
        lens = SimpleNamespace()
        for name,direct,indirect in [('direct',True,False),('indirect',False,True),
                                     ('black',False,False),('both',True,True)]:
            row = op.configure(studio,lens,name)
            self.assertEqual(row['DirectLighting'],direct)
            self.assertEqual(row['GlobalIllumination'],indirect)
            self.assertEqual(row['SkyLighting'],indirect)
        self.assertRaises(ValueError,op.configure,studio,lens,'ambient')

    def test_channels(self):
        source = np.full((4,4,4),[.5,.5,1.,.75])
        target = source.copy()
        target[1:3,1:3] = [.4,.54,.97,.55]
        support = np.zeros((4,4))
        support[1:3,1:3] = 1.
        fields = dict(access=np.full((4,4),.55),support=support,cosmetic=support,lip_scatter=.77*support)
        t = op.split(source,target,fields)
        np.testing.assert_array_equal(t['direction'][...,3],source[...,3])
        np.testing.assert_array_equal(t['access'][...,:3],source[...,:3])
        np.testing.assert_array_equal(t['clear'][...,3],1.)
        np.testing.assert_array_equal(t['stock'],source)
        np.testing.assert_allclose(t['scatter'][...,0],.77*support)
        target[2,2,3] *= .75
        self.assertRaises(ValueError,op.split,source,target,fields)

    def test_illumination_and_return(self):
        xy = np.indices((24,32)).reshape(2,-1).T
        dark = np.zeros((2,len(xy),3))
        lit = op.lighting(dark,dark+.5,dark+.25,dark+.75,xy)
        json.dumps(lit,allow_nan=False)
        self.assertTrue(lit['resolved'])
        self.assertEqual(lit['relative_interaction'],0.)
        self.assertFalse(op.lighting(dark,dark+.5,dark,dark+.5,xy)['resolved'])
        self.assertEqual(op.response(dark,dark+.1,xy,release=dark+.1)['status'],'within_noise')
        self.assertEqual(op.response(dark+.5,dark+.5001,xy)['status'],'within_noise')
        self.assertEqual(op.response(dark+.5,dark+.4,xy)['darker'],len(xy))
        self.assertRaises(ValueError,op.response,dark,dark,xy*0)
        self.assertRaises(ValueError,op.response,dark[:1],dark,xy)
        # A visible but non-repeating glint cannot support a response.
        flare = dark.copy()
        flare[0] = 1.
        self.assertEqual(op.response(dark,flare,xy)['status'],'within_noise')

    def test_lip_discontinuity(self):
        xy = np.array([[0,1],[0,2],[0,3],[0,4],[0,6],[1,1],[1,2]])
        a = np.array([0.,.2,.7,1.,0.,1.,0.])
        row = op.border(a,np.zeros_like(a),a,xy)
        self.assertEqual(row['transitions'],2)
        self.assertEqual(row['hard'],1)
        self.assertEqual(row['intermediate_median'],1.)
        self.assertEqual(row['overlap'],0)


if __name__=='__main__':
    unittest.main()
