"""Representation, transition and regression checks without a running editor."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_groom_lod as lod


def observed(level=-1,shown=True):
    return dict(requested_lod=level,component_visible=shown,
                groups=[dict(group=0,selected_lod=max(0,level),geometry='STRANDS',
                             instance_available=True,lod_visible=level<1)])


def controls():
    return {name:[dict(added=observed(shown=mode!='off'),
                       stock=observed(-1 if level is None else level,mode=='both')) for _ in range(2)]
            for name,mode,level in lod.SEQUENCE}


class Transitions(unittest.TestCase):
    def test_requested_not_proof(self):
        rows=controls()
        start=rows['home'][0]
        read=lod.transitions(start,rows)
        self.assertTrue(read['maintained'] and read['retrace'] and read['selected'])
        self.assertFalse(read['levels']['far']['stock'])
        for m in rows['far']:
            m['stock']['groups'][0]['selected_lod']=0
        self.assertFalse(lod.transitions(start,rows)['selected'])
        rows['next'][0]['stock']['groups'][0]['selected_lod']=-1
        self.assertFalse(lod.transitions(start,rows)['retrace'])

    def test_continuous_detail_records_actual_counts(self):
        rows=controls()
        start=rows['home'][0]
        for tag in ('next','back'):
            for i, observation in enumerate(rows[tag]):
                observation['stock']['groups'][0].update(selected_lod=0,lod_visible=True,
                    active_curves=48-i,active_points=160-3*i,screen_size=.32,auto_lod=True)
        proof=lod.transitions(start,rows)
        self.assertTrue(proof['resolved'] and proof['retrace'])
        self.assertFalse(proof['selected'])
        self.assertEqual(proof['levels']['next']['readings']['stock'][1][0]['active_curves'],47)
        rows['next'][1]['stock']['groups'][0]['active_curves']=0
        self.assertFalse(lod.transitions(start,rows)['resolved'])
        rows['next'][1]['stock']['groups'][0]['active_curves']=-1
        with self.assertRaises(ValueError):
            lod.transitions(start,rows)

    def test_missing_or_unrestored(self):
        rows=controls()
        start=rows['home'][0]
        rows['release'][1]['stock']['requested_lod']=1
        with self.assertRaises(ValueError):
            lod.transitions(start,rows)
        del rows['release']
        with self.assertRaises(ValueError):
            lod.transitions(start,rows)

    def test_repeated_disappearance(self):
        off=np.zeros((80,80,3),np.uint8)
        seen=off.copy()
        seen[10:55,25]=15
        frames={name:[(off if mode=='off' else seen).copy() for _ in range(2)] for name,mode,_ in lod.SEQUENCE}
        tips=np.array([(25,y) for y in range(10,55)])
        result=lod.compare(frames,tips)
        self.assertTrue(result['maintained'] and result['retrace'])
        frames['next']=[off.copy(),off.copy()]
        result=lod.compare(frames,tips)
        self.assertFalse(result['maintained'] or result['retrace'])
        self.assertTrue(result['steps']['near_next']['local'])


if __name__=='__main__':
    unittest.main()
