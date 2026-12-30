"""Regional projection and per-face transaction boundaries."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('surface_scatter',
    Path(__file__).resolve().parents[1]/'create_metahuman/portrait_surface_scatter.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


class RegionalTransport(unittest.TestCase):
    def setUp(self):
        y,x = np.ogrid[:60,:80]
        self.cap = np.where(x<40,.55,.85)+0.*y
        self.left = (self.cap<.7).astype(float)
        self.trust = np.ones_like(self.cap)
        self.masks = {'Face Oral Lip Upper':(y+0*x<30)*1.,'Face Oral Lip Lower':(y+0*x>=30)*1.}

    def test_distance_and_delta_stay_separate(self):
        a,b = self.masks.values()
        wet = -.04*a
        dry = .025*b
        result = op.project(self.cap,self.trust,self.masks,self.left,wet=wet,dry=dry)
        upper,lower = self.masks
        self.assertAlmostEqual(result['distance'][upper],.85)
        self.assertAlmostEqual(result['distance'][lower],.85)
        self.assertAlmostEqual(result['roughness'][upper],-.04)
        self.assertAlmostEqual(result['roughness'][lower],.025)
        self.assertEqual(len(result['checks'][upper]['distance']),4)
        self.assertRaises(ValueError,op.project,self.cap,self.trust,self.masks,self.left,wet=dry,dry=wet)

    def test_missing_and_opposing_half_hold(self):
        gate = self.trust.copy()
        gate[self.left==1.] = .5
        result = op.project(self.cap,gate,self.masks,self.left,wet=-self.left*.02,dry=(1.-self.left)*.01)
        self.assertEqual(result['distance'],{})
        self.assertEqual(result['roughness'],{})
        self.assertRaises(ValueError,op.project,self.cap*2.,gate,self.masks,self.left)
        self.assertRaises(ValueError,op.project,self.cap,gate,{'Wrong':gate},self.left)

    def test_restore_even_when_capture_fails(self):
        face = SimpleNamespace(assigned=['active'])
        face.get_material = lambda i:face.assigned[i]
        face.set_material = lambda i,value:face.assigned.__setitem__(i,value)
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            with op.mount(face,0,'active','preview'):
                self.assertEqual(face.get_material(0),'preview')
                raise RuntimeError('interrupted')
        self.assertEqual(face.get_material(0),'active')
        with self.assertRaises(ValueError):
            with op.mount(face,0,'wrong','preview'):
                self.fail('unexpected slot changed')

    def test_isolation(self):
        direct = dict(DirectLighting=True,SkyLighting=False,GlobalIllumination=False,
                      ReflectionEnvironment=False,AntiAliasing=False,TemporalAA=False)
        settings = {k:op.flags(direct,k) for k in ('dark','specular','bypass','diffuse')}
        self.assertEqual(settings['diffuse'],dict(settings['bypass'],SubsurfaceScattering=True))
        self.assertEqual(settings['specular'],dict(settings['dark'],Specular=True))
        self.assertFalse(settings['specular']['Diffuse'])
        self.assertNotIn('Diffuse',direct)
        self.assertRaises(ValueError,op.flags,dict(direct,SkyLighting=True),'specular')


if __name__=='__main__':
    unittest.main()
