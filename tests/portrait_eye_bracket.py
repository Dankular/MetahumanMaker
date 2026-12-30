"""Native readiness and iris glare tests using synthetic sensors."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('eye_bracket_worker',
    Path(__file__).resolve().parents[1]/'create_metahuman/portrait_eye_bracket.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


class EyeBracket(unittest.TestCase):
    def make_view(self):
        y,x = np.indices((96,96))
        pts = np.stack((x,y),axis=2)+.5
        dist = np.linalg.norm(pts-48.,axis=2)
        rgb = np.broadcast_to(np.where(dist<24.,48,150)[...,None],(96,96,3)).astype(np.uint8)
        return dict(rgb=rgb,valid=dist<23.,glare=(dist>24.),pixels=pts,lo=np.zeros(2),
            fit=dict(radius=24.,centre=np.array([48.,48.])),row={})

    def test_hot_pixels_separate_from_bright_outer_ring(self):
        view = self.make_view()
        view['rgb'][43:46,31:34] = 220
        cleaned = op.glare(view)
        self.assertTrue(cleaned['cores'][44,32])
        self.assertFalse(cleaned['cores'][48,73])
        self.assertGreater(cleaned['highlights']['additional'],8)
        self.assertFalse(cleaned['highlights']['leak'])
        self.assertTrue(view['valid'][44,32])

    def test_arc_is_signed_without_moving_gaze(self):
        view = op.glare(self.make_view())
        optics = SimpleNamespace(IRIS=1.,LUMA=np.array([.2126,.7152,.0722]),
            project=lambda points,pose:(points,np.ones(len(points),bool)),
            _pixels=lambda model,rim:48.+model['radius']*rim,
            _unit=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True),
            _bounds=lambda fit,p:(1.,1.,np.ones(p.shape[:2],bool)))
        worker = SimpleNamespace(op=optics,_model=lambda v,f:dict(yaw=0.,radius=20.*f,centre=v['fit']['centre']))
        over = op.arc(worker,view,factor=1.4)
        under = op.arc(worker,view)
        for side in ('left','right'):
            self.assertLess(over[side]['signed_px'],-3.)
            self.assertGreater(under[side]['signed_px'],3.)
        view['cores'][:]=True
        self.assertEqual(op.arc(worker,view)['left']['status'],'insufficient')

    def test_native_source_and_residency(self):
        import json
        source = object()
        private = SimpleNamespace(get_path_name=lambda:'/Engine/Transient.Snapshot')
        info = dict(virtual=False,width=128,height=128,mips=8,resident=8,source='a'*40,
                    srgb=False,pixel_format=5,compression=3)
        new = dict(info)
        host = SimpleNamespace(CreateMHTextureProbe=SimpleNamespace(
            read_portrait_texture=lambda t:json.dumps(info if t is source else new),
            freeze_portrait_texture=lambda *args:private))
        def trial():
            return op.freeze(host,source,source,width=128,height=128)
        self.assertIs(trial()[0],private)
        new['resident'] = 1
        self.assertRaises(RuntimeError,trial)
        new.update(resident=8,source='b'*40)
        self.assertRaises(RuntimeError,trial)


if __name__=='__main__':
    unittest.main()
