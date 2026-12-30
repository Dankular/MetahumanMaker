import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_body_light as studio


class BodyStudio(unittest.TestCase):
    def setUp(self):
        points={'head':[0,0,155],'pelvis':[0,0,95],'neck_01':[0,0,144]}
        for k,z in [('ball',0),('thigh',90),('calf',48),('foot',7),('lowerarm',110),('hand',87)]:
            for side,x in [('_l',15),('_r',-15)]:
                points[k+side]=[x,0,z]
        self.points=points
        self.cam=dict(at=[0,425,80],right=[1,0,0],ahead=[0,-1,0],down=[0,0,-1],focal=2200)

    def test_scale_and_reach(self):
        import math
        lamp=studio.geometry(self.points,self.cam)
        self.assertLess(lamp['reach'],math.dist(lamp['at'],self.points['neck_01'])-10)
        larger=studio.geometry({k:[1.2*x for x in v] for k,v in self.points.items()},self.cam)
        self.assertAlmostEqual(larger['gain'],1.44*lamp['gain'])
        self.assertAlmostEqual(larger['height'],1.2*lamp['height'])
        self.points['ball_r'][2]=20
        with self.assertRaises(ValueError):
            studio.geometry(self.points,self.cam)

    def test_reviewed_panel_is_view_specific(self):
        import portrait_queue as q
        shape=studio.geometry(self.points,self.cam,framing='figure')
        live=dict(camera=self.cam,lights={'key':10},assembly={'body':2},pose={'arm':1.},tracks={'foot':[0]})
        row={key:q._stamp(value) for key,value in live.items()}
        live.update(dict(dna='a'*64,version='b'*64,bias=.4,shape=shape))
        row.update({key:v for key,v in live.items() if key not in row})
        pair=dict(passed=True,gain=[.3,.3,.2],repeat=[.04,.01,.03])
        row.update(samples=6,status='reviewed',review='c'*64,report='d'*64,applied=False,
            test=dict(eligible=True,head=dict(clear=True),paired={'leg':pair},head_change=.5,hand_clipping=.003),
            spec=[8,[.94,.97,1],'figure'])
        power,colour=q.panel_choice(row,**live)
        lamp=dict(candela=shape['gain']*power,rgb=colour,shape=shape)
        self.assertEqual(q.panel_receipt(row,lamp)['report'],row['report'])
        with self.assertRaises(ValueError):
            q.panel_choice(row,**dict(live,pose={'arm':0.}))
        with self.assertRaises(ValueError):
            q.panel_choice(row,**dict(live,camera=dict(self.cam,focal=800)))
        with self.assertRaises(ValueError):
            q.panel_receipt(row,dict(lamp,candela=power+.01))
        pair['gain'][0]=.01
        with self.assertRaises(ValueError):
            q.panel_choice(row,**live)

    def test_projection(self):
        pts=studio.probes(self.points,self.cam,1408,2048)
        self.assertEqual(len(pts),13)
        self.assertAlmostEqual(pts['neck'][0],704)
        self.assertGreater(pts['knee_l'][1],pts['lower_thigh_l'][1])
        self.assertGreater(pts['knee_l'][0],pts['knee_r'][0])
        self.assertGreater(pts['forearm_l'][1],pts['outer_forearm_l'][1])


if __name__=='__main__':
    unittest.main()
