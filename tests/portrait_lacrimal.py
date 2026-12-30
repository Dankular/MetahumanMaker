"""Anatomical mask registration and colour transition tests without image assets."""
from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
try:
    import portrait_lacrimal as op
finally:
    sys.path.pop(0)


class Lacrimal(unittest.TestCase):
    def test_exact_pixel_transfer_and_mask_coverage(self):
        camera = dict(at=[0.,0.,1.],ahead=[0.,0.,1.],down=[0.,1.,0.],focal=1024.)
        mask = np.zeros((128,128))
        mask[51:58,28:43] = 1.
        y,x = np.mgrid[51:58,28:43].reshape(2,-1)
        p = np.column_stack((x,y))+.5
        row = op._project(p,camera,128,camera,mask)
        self.assertEqual(row['fraction'],1.)
        self.assertEqual(row['mask_pixels'],len(p))
        self.assertIsNone(op._project(p,camera,128,dict(camera,focal=4096.),mask)['fraction'])
        with self.assertRaises(ValueError):
            op._project(p,camera,128,dict(camera,at=[0.,0.,2.]),mask)

    def test_different_signs_and_missing_bands_are_independent(self):
        def read(red,brightness):
            return dict(inner='left',bands=[dict(span=list(s),samples=36,status='measured',
                       redness=r,brightness=b) for s,r,b in zip(op.corner._BANDS,red,brightness)])
        ref = read([2.,1.6,1.3,1.],[.6,.7,.8,.9])
        current = read([2.,1.8,1.7,1.],[.7,.75,.7,.9])
        result = op.residual(ref,[current,current])
        self.assertGreater(result['width']['signed'][0],0.)
        self.assertEqual([row['brightness']['sign'] for row in result['bands']],
                         ['positive','positive','negative','unresolved'])
        ref['bands'][2]['status']='insufficient'
        result = op.residual(ref,[current,current])
        self.assertIsNone(result['width'])
        self.assertEqual(result['bands'][2]['status'],'insufficient')
        self.assertRaises(ValueError,op.residual,ref,[current,dict(current,inner='right')])

    def test_no_half_contrast_extrapolation(self):
        def span(y):
            return op._span([dict(span=list(x),redness=v,status='measured')
                             for x,v in zip(op.corner._BANDS,y)])
        self.assertIsNone(span([2.,1.,2.,1.]))
        self.assertIsNone(span([1.,1.,1.,1.]))
        self.assertAlmostEqual(span([2.,1.5,1.25,1.]),.11)


if __name__=='__main__':
    unittest.main()
