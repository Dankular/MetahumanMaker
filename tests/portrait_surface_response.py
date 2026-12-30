"""Paired key-light subtraction propagates source half precision and return uncertainty."""
from pathlib import Path
import importlib.util
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('paired_response',
    Path(__file__).resolve().parents[1]/'create_metahuman/portrait_surface_response.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


class DualExposure(unittest.TestCase):
    def setUp(self):
        self.xy = np.indices((48,64)).reshape(2,-1).T
        self.h = np.linspace(-1.,1.,len(self.xy))
        self.base = np.ones((2,len(self.xy),3))
        self.k = (self.base*1.03,self.base)

    def test_rounding_from_sources(self):
        trial = self.k[0]+.001,self.k[1]
        q = op.difference(self.k,trial,self.k,self.xy)
        self.assertEqual(q['resolved'],0)
        self.assertEqual(q['response'],'unresolved')
        bright = self.k[0]+.005,self.k[1]
        self.assertEqual(op.difference(self.k,bright,self.k,self.xy)['resolved'],len(self.xy))
        self.assertEqual(op.difference(self.k,bright,bright,self.xy)['resolved'],0)

    def test_specular_and_diffuse(self):
        f = self.h[None,:,None]*.015
        diffuse = self.k[0]+f,self.k[1]+f
        q = op.difference(self.k,diffuse,self.k,self.xy,predictor=self.h)
        self.assertEqual((q['resolved'],q['direction']),(0,'unresolved'))
        specular = self.k[0]+f,self.k[1]
        q = op.difference(self.k,specular,self.k,self.xy,predictor=self.h)
        self.assertEqual((q['response'],q['direction']),('detected','positive'))
        self.assertEqual(op.difference(self.k,specular,self.k,self.xy,predictor=-self.h)['direction'],'negative')

    def test_noise_and_missing_cells(self):
        target = self.k[0].copy()
        target[1] += .04
        q = op.difference(self.k,(target,self.k[1]),self.k,self.xy)
        self.assertEqual(q['resolved'],0)
        self.assertRaises(ValueError,op.difference,self.k,self.k,self.k,self.xy*0)
        self.assertRaises(ValueError,op.difference,self.k,self.k,self.k,self.xy,predictor=self.h[:-1])
        self.assertRaises(ValueError,op.difference,(target*1.e6,self.k[1]),self.k,self.k,self.xy)


if __name__=='__main__':
    unittest.main()
