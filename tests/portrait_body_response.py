import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_body_response as panel


class Checks(unittest.TestCase):
    def test_controls_carry_their_own_noise(self):
        image=np.full((2,512,3),120,dtype=np.uint8)
        image[1]+=4
        clean=panel.protect_head(image,image[::-1],image)
        self.assertTrue(clean['clear'])
        self.assertEqual(clean['delta'],0)
        tinted=panel.protect_head(image,image+10,image)
        self.assertFalse(tinted['clear'])
        self.assertGreater(tinted['delta'],2)
        held=panel.protect_head(image,image,image+18)
        self.assertGreater(held['delta'],2)

    def test_shifted_patch_rejected_even_when_median_is_stable(self):
        image=np.full((2,500,3),134,dtype=np.uint8)
        changed=image.copy()
        changed[:,:30,1]+=5
        result=panel.protect_head(image,changed,image)
        self.assertFalse(result['clear'])
        self.assertEqual(result['joint']['bias'],[0.,0.,0.])

    def test_patch_mask(self):
        img=np.full((40,60,3),146,dtype=np.uint8)
        mask=np.ones((40,60))
        mask[:,:20]=0.
        samples=panel.zones(img,mask,dict(knee=[40,20],cloth=[10,20],off=[60,90]))
        self.assertEqual(list(samples),['knee'])
        self.assertEqual(samples['knee']['rgb'],[146.]*3)

    def test_each_side_and_visible_view(self):
        samples=dict(neck=dict(rgb=[172]*3),knee=dict(rgb=[143]*3))
        obs=panel.observations(samples,{'a':dict(knee=[.99]*3),'b':dict(arm=[1.]*3)})
        self.assertIsNone(obs['b/arm'])
        self.assertEqual(len(obs),2)
        def pair(x,y):
            return [dict(knee=[x]*3,arm=[y]*3) for _ in range(2)]
        base=pair(.3,.4)
        def check(trial,release=base,head=0.,clip=0.):
            return panel.assess(base,trial,release,max_head_delta=head,clipping=clip)['eligible']
        self.assertTrue(check(pair(.15,.16)))
        self.assertFalse(check(pair(.15,.41)))
        self.assertFalse(check(pair(.15,.16),pair(.19,.42)))
        self.assertFalse(check(pair(.15,.16),head=4.))
        self.assertFalse(check(pair(.15,.16),clip=.05))


if __name__=='__main__':
    unittest.main()
