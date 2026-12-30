"""Paired Unreal scene captures and native frame measurements for a fitted portrait.

Load in an isolated Unreal editor with the Maker bridge. The host retains the rig,
light, garment and shader controls for all phases. Each run owns one persistent
view state and one render target. No texture, asset or level is saved.
"""
import json
import math
from contextlib import contextmanager, ExitStack

try:
    from . import portrait_virtual as vt, unreal_portrait_render as render
except ImportError:
    import portrait_virtual as vt, unreal_portrait_render as render


def schedule(orbit, anchors, *, still=36, travel=48):
    """Match the two material routes through hard cuts, an orbit and a dolly."""
    vt.check(2<=still<=512 and 2<=travel<=512 and 3*still+2*travel<=1800, 'Invalid frame budget')
    result=[]
    def camera(angle, width):
        return orbit(anchors,angle,distance=width*3.5,span=width,pitch=-8.)
    def append(label, index, angle, width, cut):
        result.append(dict(group=label,index=index,cut=cut,camera=camera(angle,width)))
    for label,angle,width in (('wide',-26.,104.),('close',26.,24.)):
        for i in range(still):
            append(label,i,angle,width,i==0)
    for i in range(travel):
        append('orbit',i,26.-52.*(i+1)/travel,24.,False)
    for i in range(travel):
        append('dolly',i,-26.,24.+80.*(i+1)/travel,False)
    for i in range(still):
        append('return',i,-26.,104.,False)
    return result


@contextmanager
def camera(ue, actors, world, steps, *, bias, hidden=(), size=2048, source='beauty'):
    """Only capture on a measured request. Remain off the user's interactive viewport."""
    vt.check('-renderoffscreen' in ue.SystemLibrary.get_command_line().lower(),
             'Use an isolated offscreen editor for the streaming test')
    vt.check(size in (512,1024,2048,4096) and steps and math.isfinite(bias),'Invalid capture settings')
    base=steps[0]['camera']
    raw=source=='albedo'
    vt.check(raw or source=='beauty','Invalid camera pass')
    flags=ue.TextureRenderTargetFormat
    rl=ue.RenderingLibrary
    with ExitStack() as stack:
        selection=actors.get_selected_level_actors()
        if selection:
            stack.callback(actors.set_selected_level_actors,selection)
        target=rl.create_render_target2d(world,size,size,flags.RTF_RGBA16F if raw else flags.RTF_RGBA8)
        vt.check(target is not None, 'Insufficient space for portrait target')
        stack.callback(rl.release_render_target2d,target)
        def rotation(view):
            return ue.MathLibrary.make_rot_from_xz(ue.Vector(*view['ahead']),ue.Vector(*[-v for v in view['down']]))
        shot=actors.spawn_actor_from_class(ue.SceneCapture2D,ue.Vector(*base['at']),rotation(base),True)
        vt.check(shot is not None, 'Unable to spawn matched camera')
        stack.callback(actors.destroy_actor,shot)
        lens=shot.capture_component2d
        lens.capture_every_frame=False
        lens.capture_on_movement=False
        lens.ignore_screen_percentage=True
        lens.use_ray_tracing_if_enabled=True
        lens.always_persist_rendering_state=True
        for actor in hidden:
            lens.hide_actor_components(actor)
        src=ue.SceneCaptureSource
        lens.capture_source=src.SCS_BASE_COLOR if raw else src.SCS_FINAL_COLOR_LDR
        lens.texture_target=target
        stack.callback(setattr,lens,'texture_target',None)
        render._expose(lens,bias)
        last=None
        def draw(row):
            nonlocal last
            view=row['camera']
            if view!=last:
                shot.set_actor_location_and_rotation(ue.Vector(*view['at']),rotation(view),False,True)
                lens.fov_angle=2*math.degrees(math.atan(512./view['focal']))
                last=view
            lens.camera_cut_this_frame=row['cut']
            lens.capture_scene()
        yield draw,target


@contextmanager
def override(ue, face, expected, replacement):
    """Override a single temporary slot and restore its precise original value."""
    probe=ue.CreateMHTextureProbe
    vt.check(face.get_material(0)==expected and replacement!=expected and
             replacement.get_path_name().startswith('/Engine/Transient.') and
             probe.portrait_material_ready(expected) and probe.portrait_material_ready(replacement),
             'Require fully compiled fitted and comparison shaders')
    try:
        face.set_material(0,replacement)
        vt.check(face.get_material(0)==replacement, 'Missing portrait override')
        yield
        vt.check(face.get_material(0)==replacement and probe.portrait_material_ready(replacement),
                 'Material changed during the camera pass')
    finally:
        face.set_material(0,expected)
        vt.check(face.get_material(0)==expected,'Unable to restore the original fitted material')


def start(ue, steps, draw, *, warmup=16, drain=32):
    """One named sample per engine tick. Do not time file output or stats collection."""
    vt.check(2<=len(steps)<1900 and 8<=warmup<=128 and 8<=drain<=128,'Invalid stats window')
    probe=ue.CreateMHTextureProbe
    session=probe.begin_portrait_stats()
    vt.check(session>0,'An exclusive stats session is required')
    control=dict(frame=0,finished=False)
    def finish():
        if not control['finished']:
            control['finished']=True
            try:
                if 'hook' in control:
                    ue.unregister_slate_post_tick_callback(control.pop('hook'))
            finally:
                control['result']=probe.end_portrait_stats(session)
    def tick(unused):
        control['frame']+=1
        index=control['frame']-warmup-1
        try:
            if 0<=index<len(steps):
                vt.check(probe.mark_portrait_frame(session,index+1),'Duplicate engine frame')
                draw(steps[index])
            if index>=len(steps)+drain-1:
                finish()
        except BaseException as e:
            control['error']=repr(e)
            finish()
    try:
        control['hook']=ue.register_slate_post_tick_callback(tick)
        return control,finish
    except BaseException:
        finish()
        raise


def observations(steps, control):
    """Return all markers. GPU timing is for the last completed whole editor frame."""
    vt.check(control['finished'] and 'error' not in control,control.get('error','Incomplete streaming test'))
    readings=vt.counters(json.loads(control['result']),minimum=len(steps))
    vt.check(len(readings)==len(steps),'Changed stats schedule')
    return [dict(row,group=step['group'],index=step['index'],cut=step['cut'])
            for row,step in zip(readings,steps)]
