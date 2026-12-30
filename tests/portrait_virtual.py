import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import portrait_virtual as vt


class Pair(unittest.TestCase):
    def source(self):
        meta=dict(width=1024,height=1024,compression=1,srgb=False,source='a'*40,
                  source_format=6,pixel_format=8,mips=11)
        return dict(virtual=dict(meta,virtual=True),resident=dict(meta,virtual=False,resident=11,bytes=1000))

    def test_material_pair(self):
        pair=self.source()
        self.assertEqual(vt.verify_pair(pair)['source'],'a'*40)
        for k,value in [('width',2048),('compression',3),('srgb',True),
                        ('source','b'*40),('virtual',False)]:
            pair=self.source()
            pair['virtual'][k]=value
            with self.assertRaises(ValueError):
                vt.verify_pair(pair)
        pair=self.source()
        pair['resident']['resident']=10
        with self.assertRaises(ValueError):
            vt.verify_pair(pair)

    def test_frame_identity(self):
        data=dict(samples={str(i):dict(frame=100+i,delta_ms=11,gpu_ms=8) for i in [1,2]},
                  counters=[dict(stats_frame=200+i,STAT_MakerSample=i,STAT_TotalPhysicalMemory=900)
                            for i in [2,1]])
        stream=vt.counters(data)
        self.assertEqual([x['frame'] for x in stream],[101,102])
        self.assertNotIn('misses',stream[0])
        data['counters'][0]['STAT_NumPageVisibleNotResident']=0
        self.assertEqual(vt.counters(data)[1]['misses'],0)
        data['counters'][0]['STAT_NumPageVisibleNotResident']=-2
        with self.assertRaises(ValueError):
            vt.counters(data)
        data['counters'][0]=data['counters'][1].copy()
        with self.assertRaises(ValueError):
            vt.counters(data)
        data['counters'].pop()
        with self.assertRaises(ValueError):
            vt.counters(data)


if __name__=='__main__':
    unittest.main()
