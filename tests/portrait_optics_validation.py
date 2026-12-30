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


if __name__=='__main__':
    unittest.main()
