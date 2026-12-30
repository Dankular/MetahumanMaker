"""Portable capture lifetime and readback tests for the Unreal adapter."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import unreal_portrait_quality as quality
import unreal_portrait_virtual as motion


class Pipeline(unittest.TestCase):
    def ready(self):
        state=dict(game_thread=True,can_render=True,checked=True,active=True,complete=True,same=True,
                   shader_map=True,ready=True,fallback=False,feature_level=4)
        return dict(blocking=True,slots={str(i):dict(state=dict(state),slot=str(i),material='M') for i in range(9)},
                    iris={str(i):dict(mips=11,resident=11,source='a') for i in (3,4)})

    def test_require_complete(self):
        a,b=self.ready(),self.ready()
        self.assertEqual(quality.capture(a,b),b)
        for key in ('can_render','checked','same','complete','shader_map','active'):
            b=self.ready()
            b['slots']['7']['state'][key]=False
            with self.assertRaises(ValueError):
                quality.capture(a,b)
        b=self.ready()
        b['iris']['4']['resident']=8
        self.assertFalse(quality.fit_ready(b))
        del b['iris']['4']
        self.assertFalse(quality.fit_ready(b))
        b=self.ready()
        b['slots']['5']['material']='other'
        with self.assertRaises(ValueError):
            quality.capture(a,b)
        a['blocking']=False
        self.assertFalse(quality.fit_ready(a))

    def test_shader_poll_primes_all_slots(self):
        m=Mock()
        m.get_material_slot_names.return_value=['a','b','c']
        p=Mock()
        p.read_portrait_material.return_value='{"ready":false}'
        ue=SimpleNamespace(CreateMHTextureProbe=p,SystemLibrary=Mock())
        self.assertFalse(quality.ready(quality.inspect(ue,m,[0,1,2])))
        self.assertEqual(p.read_portrait_material.call_count,3)
        with self.assertRaises(ValueError):
            quality.inspect(ue,m,[0,3])

    def test_deferred_render_and_error_restore(self):
        from unittest.mock import patch
        for fail in (True,False):
            ue=Mock()
            face=Mock()
            face.get_material_slot_names.return_value=['head']
            ue.CreateMHTextureProbe=None
            values={k:3 for k in quality.CINEMATIC}
            values[quality.RAY_SETTING]=1
            original=values.copy()
            ue.SystemLibrary.get_console_variable_int_value.side_effect=values.__getitem__
            def change(world,command):
                k,v=command.split()
                values[k]=int(v)
            ue.SystemLibrary.execute_console_command.side_effect=change
            ue._cm_portrait_pending=None
            output=Mock()
            draw=Mock(return_value={'height':2048})
            if fail:
                draw.side_effect=ValueError('Interrupted')
            with patch.object(quality.time,'monotonic',side_effect=[0.,.1,.7,.8]):
                quality.queue_frame(ue,face,draw,output)
                with self.assertRaises(RuntimeError):
                    quality.queue_frame(ue,face,draw,output)
                self.assertEqual(values['sg.ShadowQuality'],4)
                tick=ue.register_slate_post_tick_callback.call_args.args[0]
                tick(.1)
                tick(.6)
                draw.assert_not_called()
                tick(.1)
            draw.assert_called_once()
            output.assert_called_once()
            self.assertEqual(output.call_args.args[1],'Interrupted' if fail else None)
            self.assertIsNone(ue._cm_portrait_pending)
            self.assertEqual(values,original)
            ue.unregister_slate_post_tick_callback.assert_called_once()

    def test_motion(self):
        def orbit(_,angle,*,distance,span,pitch):
            return angle,span,distance/span
        steps=motion.schedule(orbit,{},still=6,travel=8)
        self.assertEqual(len(steps),34)
        self.assertEqual([x['group'] for x in steps if x['cut']],['wide','close'])
        self.assertEqual(steps[0]['camera'],steps[-1]['camera'])
        self.assertTrue(all(x['camera'][2]==3.5 for x in steps))

    def test_ticks(self):
        ue=Mock()
        native=ue.CreateMHTextureProbe
        native.begin_portrait_stats.return_value=6
        native.mark_portrait_frame.return_value=True
        native.end_portrait_stats.return_value=json.dumps(dict(
            samples={str(i):dict(frame=20+i,delta_ms=i,gpu_ms=i+.1) for i in (1,2)},
            counters=[dict(stats_frame=75+i,STAT_MakerSample=i) for i in (2,1)]))
        steps=[dict(group='wide',cut=True,index=0),dict(group='wide',cut=False,index=1)]
        draws=[]
        trial,stop=motion.start(ue,steps,draws.append,warmup=8,drain=8)
        tick=ue.register_slate_post_tick_callback.call_args.args[0]
        for _ in range(18):
            tick(.02)
        self.assertEqual(draws,steps)
        self.assertEqual(motion.observations(steps,trial)[0]['gpu_ms'],1.1)
        stop()
        ue.unregister_slate_post_tick_callback.assert_called_once()
        native.end_portrait_stats.assert_called_once_with(6)

    def test_failed_tick_stops_sampling(self):
        ue=Mock()
        native=ue.CreateMHTextureProbe
        native.begin_portrait_stats.return_value=7
        native.mark_portrait_frame.return_value=False
        trial,stop=motion.start(ue,[{},{}],Mock(),warmup=8,drain=8)
        tick=ue.register_slate_post_tick_callback.call_args.args[0]
        for _ in range(9):
            tick(.02)
        stop()
        self.assertIn('Duplicate',trial['error'])
        native.end_portrait_stats.assert_called_once_with(7)

    def test_restore_even_when_draw_fails(self):
        ue=Mock()
        face=Mock()
        source=Mock()
        active=Mock()
        active.get_path_name.return_value='/Engine/Transient.Snapshot'
        current=[source]
        face.get_material.side_effect=lambda i:current[i]
        face.set_material.side_effect=current.__setitem__
        with self.assertRaises(IOError):
            with motion.override(ue,face,source,active):
                self.assertIs(current[0],active)
                raise IOError('cancel')
        self.assertIs(current[0],source)


if __name__=='__main__':
    unittest.main()
