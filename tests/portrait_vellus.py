"""Paired strand measurements and native guard checks without any private photo fixtures."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_vellus as worker


class Visibility:
    def __init__(self, value=True, blocked=False):
        self.value=value
        self.blocked=blocked

    def is_visible(self):
        return self.value

    def set_visibility(self, value, propagate):
        if not self.blocked:
            self.value=value


class Vellus(unittest.TestCase):
    def test_frontal_axes_and_held_lens(self):
        landmarks={'FACIAL_L_Eye':[3,8,7],'FACIAL_R_Eye':[-3,8,7],
                   'FACIAL_L_Ear':[7,0,6],'FACIAL_R_Ear':[-7,0,6]}
        data=worker.series(landmarks)
        self.assertEqual(len(data),40)
        self.assertEqual({row['camera']['focal'] for row in data.values()},{3584.})
        for row in data.values():
            cam=row['camera']
            self.assertAlmostEqual(np.linalg.det([cam[k] for k in ('right','down','ahead')]),-1.)
            pitch=worker.project(np.array([landmarks['FACIAL_L_Eye'],landmarks['FACIAL_R_Eye']]),cam,1024)
            self.assertGreater(pitch[0,0],pitch[1,0])
        self.assertEqual({k for row in data.values() for k in row['regions']},set(worker.REGIONS))

    def test_silhouette_does_not_count_skin_or_hidden_tips(self):
        skin=np.array([[-1,0,0],[1,0,0],[0,0,1.5]])
        camera=dict(at=[0,5,0],right=[1,0,0],ahead=[0,-1,0],down=[0,0,-1],focal=650.)
        tips=np.array([[[0,.5,.5]],[[0,-.5,.5]],[[1.5,0,.5]]])
        report=worker.silhouette(tips,np.array([0,0,0]),skin,np.array([[0,1,2]]),camera,128)
        self.assertEqual(report['L_cheek']['visible'],2)
        self.assertEqual(len(report['L_cheek']['pixels']),1)

    def test_restoration(self):
        a,b=Visibility(),Visibility(blocked=True)
        with self.assertRaises(ValueError):
            worker.display(a,b,'off')
        self.assertTrue(a.is_visible())
        self.assertTrue(b.is_visible())
        worker.display(a,b,'stock')
        self.assertFalse(a.is_visible())

    def test_measurement_distinguishes_overlap_noise_and_distance(self):
        def frame(value):
            v=np.zeros((100,100,3),np.uint8)
            v[50,50]=value
            return v
        images={k:[frame(v),frame(v+1)] for k,v in dict(off=20,added=80,stock=48,both=80).items()}
        tips=np.array([[50.,50.]])
        row=worker.measure(images,tips,radius=0)
        self.assertEqual(row['edge']['added']['stable'],1)
        self.assertEqual(row['edge']['stock_over_extra']['stable'],0)
        self.assertEqual(row['control']['combined']['stable'],0)
        images['both'].append(frame(20))
        self.assertEqual(worker.measure(images,tips)['edge']['combined']['stable'],0)
        with self.assertRaises(ValueError):
            worker.measure(dict(images,added=[frame(80)]),tips)


if __name__=='__main__':
    unittest.main()
