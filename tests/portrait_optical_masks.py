"""Separate light, film and uncertain components on synthetic sensors."""
from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
try:
    import portrait_optical_masks as op
    import portrait_iris_capture as capture
finally:
    sys.path.pop(0)


class Isolate(unittest.TestCase):
    def setUp(self):
        off = np.full((2,64,64),.25)
        on = off.copy()
        on[:,16:20,30:34] = 4.
        on[:,46:48,26:44] = 1.1
        self.top = (17,31)
        self.bottom = (46,34)
        dry = on.copy()
        dry[:,46:48,26:44] = .25
        self.on,self.off,self.dry,self.back = on,off,dry,on.copy()
        self.region = np.ones(on.shape[1:],bool)
        self.edge = np.zeros_like(self.region)
        self.edge[43:51] = True

    def result(self):
        return op.isolate(self.on,self.off,self.dry,self.back,iris=self.region,margin=self.edge)

    def test_keep_one_core_and_exclude_both_from_iris(self):
        out = self.result()
        self.assertTrue(out['report']['isolated'])
        self.assertTrue(out['masks']['film'][self.bottom])
        self.assertTrue(out['masks']['retained'][self.top])
        self.assertFalse(out['usable'][self.top])
        self.assertFalse(out['usable'][self.bottom])
        self.assertTrue(out['usable'][9,12])
        self.assertEqual(out['report']['film'],36)
        self.assertEqual(out['report']['components'][0]['pixel'],[32.,18.])

    def test_unrelated_second_lamp_is_not_film(self):
        self.dry[:] = self.on
        out = self.result()
        self.assertEqual(out['report']['retained'],2)
        self.assertFalse(out['report']['isolated'])
        self.assertEqual(out['report']['film'],0)

    def test_require_both_lower_contact_and_suppression(self):
        self.edge[:] = False
        out = self.result()
        self.assertTrue(out['masks']['ambiguous'][self.bottom])
        self.back[1,16:20,30:34] = .25
        self.assertEqual(self.result()['report']['retained'],0)
        self.dry = self.dry[:1]
        self.assertRaises(ValueError,self.result)

    def test_no_confidence_promotion_for_floor_or_conflicting_pupils(self):
        witness = dict(pixel=[10.,10.],status='resolved',spread_px=.2,subpixel=False)
        good = dict(pixel=[10.2,10.1],radius_px=5.,spread_px=.1)
        result = op._guard(witness,[good,good],20.)
        self.assertEqual(result['pixel'],witness['pixel'])
        self.assertFalse(result['subpixel'])
        self.assertNotIn('pixel',op._guard(witness,[good,dict(good,radius_px=2.4)],20.))
        self.assertNotIn('pixel',op._guard(witness,[good,dict(good,pixel=[20.,10.])],20.))
        self.assertNotIn('pixel',op._guard(dict(witness,status='resolution_limit'),[good,good],20.))

    def test_registered_source_and_clean_forward_transfer(self):
        y,x = np.indices((96,96))
        xy = np.stack((x,y),axis=2)+.5
        radius = np.linalg.norm(xy-48.,axis=2)
        clear = (radius>14.)&(radius<20.)
        rgb = np.full((96,96,3),85,np.uint8)
        rgb[64,36:58] = 220
        row = dict(index=0,camera_basis=np.eye(3),cornea_origin_px=[48.,48.],px_per_mm=4.)
        fit = dict(centre=np.array([50.,46.]),radius=27.,axes=np.eye(2),yaw=np.eye(3),
                   lid=np.array([[7.,48.],[28.,22.],[68.,22.],[89.,48.],[68.,67.],[28.,67.]]))
        zero = np.zeros_like(clear)
        view = op.photo(dict(row=row,side='L',fit=fit,rgb=rgb,valid=clear,cores=zero,pitch=4.,
                        occluded=zero,glare=zero,lo=np.zeros(2),pixels=xy))
        self.assertGreater(view['contact']['lower_ridge'],4)
        self.assertFalse(view['valid'][64,48])
        self.assertTrue(clear[64,48])
        layer,proof = op.registered_layer(capture,view,np.zeros_like(radius),~zero)
        self.assertGreater(proof['count'],24)
        self.assertLess(proof['max_px'],.05)
        self.assertTrue(np.all(layer['rgb']==85))
        self.assertAlmostEqual(layer['scale'],1.)


if __name__=='__main__':
    unittest.main()
