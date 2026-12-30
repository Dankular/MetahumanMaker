"""Prevent transient material and ray tracing fallbacks in the final Maker exposure.

The game tick must advance between attempts. Invoke readback on successive ticks
after the target scalability and feature settings have been applied. Never spin,
sleep or wait for a shader on the game thread.
"""
from contextlib import contextmanager, ExitStack
import time
import json

RAY_SETTING='r.RayTracing.NonBlockingPipelineCreation'


def blocking(ue, world, value):
    """Use synchronous pipeline creation for the capture. Return the prior setting."""
    lib=ue.SystemLibrary
    prior=lib.get_console_variable_int_value(RAY_SETTING)
    if value not in (0,1) or prior not in (0,1):
        raise ValueError('Unexpected ray tracing policy')
    if prior!=value:
        lib.execute_console_command(world,RAY_SETTING+' '+str(int(value)))
    if lib.get_console_variable_int_value(RAY_SETTING)!=value:
        raise RuntimeError('Ray tracing pipeline policy did not change')
    return prior


def inspect(ue, component, slots):
    """Exercise every render proxy, even if an earlier shader is still compiling."""
    probe=ue.CreateMHTextureProbe
    names=component.get_material_slot_names()
    output={}
    for i in slots:
        if type(i) is not int or not 0<=i<len(names) or str(i) in output:
            raise ValueError('Invalid portrait material index')
        material=component.get_material(i)
        if not material:
            raise ValueError('Missing portrait material at slot '+str(i))
        status=json.loads(probe.read_portrait_material(material))
        output[str(i)]=dict(slot=str(names[i]),material=material.get_base_material().get_name(),
                            state=status)
    return dict(slots=output,blocking=ue.SystemLibrary.get_console_variable_int_value(RAY_SETTING)==0)


def ready(receipt):
    """Require the actual active resource for every requested slot."""
    if receipt.get('blocking') is not True or not receipt.get('slots'):
        return False
    for row in receipt['slots'].values():
        state=row['state']
        if not (all(state.get(k) is True for k in ('game_thread','can_render','checked','same',
                                                    'active','complete','shader_map','ready'))
                and state.get('fallback') is False):
            return False
    return True


def verify(before, after):
    """Confirm resource identity before and after the last camera draw."""
    if not ready(before) or not ready(after) or before['slots'].keys()!=after['slots'].keys():
        raise ValueError('Incomplete native portrait shaders')
    for key, row in before['slots'].items():
        other=after['slots'][key]
        if (row['slot']!=other['slot'] or row['material']!=other['material'] or
                row['state']['feature_level']!=other['state']['feature_level']):
            raise ValueError('Changed portrait shader during capture')
    return after


def iris(ue, component):
    """Deduplicate an eye pair sharing a texture without merging per-eye results."""
    textures={}
    for index in (3,4):
        material=component.get_material(index)
        pattern=material.get_texture_parameter_value('Iris Pattern Masks')
        if not isinstance(pattern,ue.Texture2D) or pattern.get_editor_property('virtual_texture_streaming'):
            raise ValueError('Require a directly sampled iris mask')
        textures[str(index)]=pattern
    return textures


def residency(ue, component):
    cache={}
    observed={}
    for index,surface in iris(ue,component).items():
        key=surface.get_path_name()
        if key not in cache:
            raw=ue.CreateMHTextureProbe.read_portrait_texture(surface)
            if not raw:
                raise ValueError('Native iris texture readback unavailable')
            result=json.loads(raw)
            cache[key]={k:result[k] for k in ('mips','resident','width','height','source')}
        observed[index]=cache[key]
    return observed


def request(ue, component, ttl):
    """Bound the stream request to a short exposure. Never change asset properties."""
    if ttl!=-1 and not 1<=ttl<=180:
        raise ValueError('Invalid portrait residency time')
    seen=set()
    for texture in iris(ue,component).values():
        key=texture.get_path_name()
        if key not in seen and not texture.get_editor_property('global_force_mip_levels_to_be_resident'):
            texture.set_force_mip_levels_to_be_resident(float(ttl),0)
            seen.add(key)


def sample(ue, face):
    """Read the head and all eight other LOD0 material slots on this MetaHuman."""
    status=inspect(ue,face,range(9))
    status['iris']=residency(ue,face)
    return status


def fit_ready(row):
    return ready(row) and set(row['slots'])==set(map(str,range(9))) and set(row['iris'])=={'3','4'} and all(
        v['mips']==v['resident']>0 for v in row['iris'].values())


def capture(before, after):
    if not (fit_ready(before) and fit_ready(after)) or before['iris']!=after['iris']:
        raise ValueError('Incomplete iris mip chain or native shader')
    return verify(before,after)




CINEMATIC={'sg.'+k+'Quality':4 for k in ('ViewDistance','AntiAliasing','Shadow','GlobalIllumination',
           'Reflection','PostProcess','Texture','Effects','Foliage','Shading','Landscape')}
CINEMATIC.update({'r.MaxAnisotropy':16,'r.RayTracing.Shadows.SamplesPerPixel':4})


@contextmanager
def settings(ue,world):
    """Retain the host's startup renderer and restore every requested quality value."""
    api=ue.SystemLibrary
    def read():
        return {key:api.get_console_variable_int_value(key) for key in CINEMATIC}
    def switch(values):
        for key,value in values.items():
            if api.get_console_variable_int_value(key)!=value:
                api.execute_console_command(world,key+' '+str(int(value)))
    saved=read()
    policy=blocking(ue,world,0)
    try:
        switch(CINEMATIC)
        yield read
    finally:
        try:
            switch(saved)
            if read()!=saved:
                raise RuntimeError('Check restored Unreal scalability settings')
        finally:
            blocking(ue,world,policy)


def queue_frame(ue, face, draw, done, *, timeout=175.):
    """Call draw on a settled game tick and done after cleanup. Never wait on the game thread."""
    if timeout<=0 or timeout>=180.:
        raise ValueError('Choose an exposure within the streaming request')
    if getattr(ue,'_cm_portrait_pending',None):
        raise RuntimeError('A previous fitted portrait is still pending')
    available=hasattr(getattr(ue,'CreateMHTextureProbe',None),'read_portrait_material')
    slots=list(map(str,face.get_material_slot_names()))
    names=('eyeLeft_shader_shader','eyeRight_shader_shader')
    standard=tuple(slots[3:5])==names and len(slots)>=9
    check_iris=False
    if available and standard:
        try:
            iris(ue,face)
            check_iris=True
        except (ValueError,AttributeError):
            # Some assembled low-detail heads bake their masks and some use virtual
            # material instances. Report that limitation explicitly.
            pass
    job=dict(start=time.monotonic(),prior=None,stack=ExitStack())
    def observe():
        if not available:
            return dict(verified=False,reason='No native shader probe')
        if check_iris:
            return sample(ue,face)
        return inspect(ue,face,range(9 if standard else len(slots)))
    def tick(delta):
        output=None
        error=None
        try:
            age=time.monotonic()-job['start']
            if age>timeout:
                raise RuntimeError('Timed out waiting for settled portrait shaders and streaming')
            if age<.55:
                return
            read=job['read']()
            if read!=CINEMATIC:
                raise RuntimeError('Cinematic settings unavailable. Check engine overrides.')
            before=observe()
            if available and not (fit_ready(before) if check_iris else ready(before)):
                job['prior']=None
                return
            if job['prior']!=before:
                job['prior']=before
                return
            still=draw()
            after=observe()
            if available:
                after=capture(before,after) if check_iris else verify(before,after)
            if job['read']()!=read:
                raise RuntimeError('Scalability changed during the fitted capture')
            output=dict(still,native_quality=after,iris_residency_verified=check_iris,
                        quality=read,face_lod=face.get_predicted_lod_level())
        except Exception as exc:
            error=str(exc) or type(exc).__name__
        finally:
            if output is not None or error is not None:
                try:
                    job['stack'].close()
                except Exception as exc:
                    error='Failed to release fitted portrait settings. '+str(exc)
                finally:
                    ue._cm_portrait_pending=None
                done(output,error)
    try:
        job['read']=job['stack'].enter_context(settings(ue,face.get_world()))
        if check_iris:
            job['stack'].callback(request,ue,face,-1)
            request(ue,face,180)
        handle=ue.register_slate_post_tick_callback(tick)
        job['stack'].callback(ue.unregister_slate_post_tick_callback,handle)
        ue._cm_portrait_pending=(job,tick)
    except BaseException:
        job['stack'].close()
        raise
