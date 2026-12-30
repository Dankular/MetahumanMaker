"""An independently checked lower studio panel for standing portraits.

Fit light against exposed limb and neck samples. Do not write photographic
brightness or lamp falloff into the persistent body colour.
"""
from contextlib import contextmanager
import math


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def geometry(points, camera, *, framing='camera'):
    """Scale a near, large panel to a grounded skeleton. Protect the original head light."""
    base=sum(points['ball_'+s][2] for s in 'lr')*.5
    neck=points['neck_01']
    height=neck[2]-base
    _check(math.isfinite(height) and height>0 and max(abs(points['ball_'+s][2]-base)
           for s in 'lr')<height*.05,'Require a grounded, upright portrait')
    waist=points['pelvis']
    delta=[a-b for a,b in zip(camera['at'][:2],waist[:2])]
    radius=math.hypot(*delta)
    _check(radius>height,'Unexpected camera for standing portrait')
    hz=[d/radius for d in delta]
    _check(framing in {'camera','figure','wide'},'Unknown portrait light')
    if framing!='camera':
        side=[a-b for a,b in zip(points['thigh_l'][:2],points['thigh_r'][:2])]
        span=math.hypot(*side)
        _check(span>height*.04,'Unstable lateral axis')
        axis=[-side[1]/span,side[0]/span]
        if sum(a*b for a,b in zip(axis,hz))<0:
            axis=[-a for a in axis]
        hz=axis
    distance=.455 if framing!='wide' else .68
    target=[*waist[:2],base+height*.485]
    position=[a+height*distance*d for a,d in zip(waist[:2],hz)]+[base+height*.425]
    limit=min(math.dist(neck,position)-.075*height,math.dist(points['head'],position)-.16*height)
    _check(limit>height*.55,'Unable to separate head and figure lights')
    size=1.25 if framing=='wide' else 1.
    return dict(at=position,look=target,width=.72*height*size,height=.68*height*size,reach=limit,
                gain=(height/144.)**2)


@contextmanager
def panel(ue, actors, spec, power, colour=(1.,1.,1.)):
    """Create one temporary lower panel. Restore the actor selection and remove the light."""
    _check(0<=power<=24 and 0<spec['reach']<=500 and 0<spec['gain']<=4
           and len(colour)==3 and all(.4<=v<=1. for v in colour),'Unsafe light parameters')
    if not power:
        yield None
        return
    selected=actors.get_selected_level_actors()
    pos=ue.Vector(*spec['at'])
    rot=ue.MathLibrary.find_look_at_rotation(pos,ue.Vector(*spec['look']))
    lamp=actors.spawn_actor_from_class(ue.RectLight,pos,rot,True)
    _check(lamp,'Cannot create studio panel')
    try:
        comp=lamp.get_component_by_class(ue.RectLightComponent)
        comp.set_mobility(ue.ComponentMobility.MOVABLE)
        comp.set_source_width(spec['width'])
        comp.set_source_height(spec['height'])
        comp.set_attenuation_radius(spec['reach'])
        comp.set_cast_shadows(True)
        comp.set_specular_scale(0.)
        comp.set_light_color(ue.LinearColor(*colour,1.),False)
        comp.set_intensity_units(ue.LightUnits.CANDELAS)
        comp.set_intensity(power*spec['gain'])
        _check(abs(comp.intensity-power*spec['gain'])<.0001 and
               abs(comp.get_editor_property('attenuation_radius')-spec['reach'])<.001 and
               comp.get_editor_property('cast_shadows') and comp.get_editor_property('specular_scale')==0.,
               'Unexpected studio panel state')
        yield dict(candela=comp.intensity,shape=spec,
                   rgb=list(colour),colour=comp.get_editor_property('light_color').export_text())
    finally:
        _check(actors.destroy_actor(lamp),'Could not release panel')
        if selected:
            actors.set_selected_level_actors(selected)


def probes(points, camera, width, height):
    """Project independent bilateral stations. Use visible skin masks to reject occlusion."""
    def pixel(name):
        delta=[a-b for a,b in zip(points[name],camera['at'])]
        def dot(key):
            return sum(a*b for a,b in zip(camera[key],delta))
        depth=dot('ahead')
        _check(depth>0,'Body behind camera')
        f=camera['focal']*height/1024./depth
        return [width*.5+dot('right')*f,height*.5+dot('down')*f]
    def blend(a,b,weight):
        return [(1-weight)*x+weight*y for x,y in zip(pixel(a),pixel(b))]
    out={'neck':blend('head','neck_01',.83)}
    for side in ('_l','_r'):
        for label,a,b,f in (('knee','thigh','calf',.85),('lower_thigh','thigh','calf',.72),
                            ('forearm','lowerarm','hand',.67),('outer_forearm','lowerarm','hand',.28),
                            ('shin','calf','foot',.40),('ankle','calf','foot',.78)):
            out[label+side]=blend(a+side,b+side,f)
    return out
