"""Read the native eye shader separately from the maps supplied to it.

Safe in the live Unreal review. Never mutate the project, activate a switch
or request a shader recompile while an actor is being edited.
"""
import math

SLOTS = {'L':'eyeLeft_shader_shader', 'R':'eyeRight_shader_shader'}
CVARS = ('r.IrisNormal','r.ClearCoatNormal','r.Substrate','r.RayTracing')
MASTER = '/MetaHumanCharacter/Lookdev_UHM/Eye/Materials/M_eye_eyeball_unified.M_eye_eyeball_unified'


def route(values, quality, eye):
    """Report only the permutation we measured. Other masters can differ."""
    if values.get('r.Substrate')!=0 or quality not in (1,3):
        return 'unverified_renderer'
    if eye.get('master')!=MASTER:
        return 'unverified_master'
    if not eye.get('custom') or eye.get('baked') is not False:
        return 'unverified_branch'
    if values.get('r.IrisNormal')==0:
        return 'requires_restart'
    if values.get('r.IrisNormal')!=1:
        return 'unknown'
    if not eye.get('map') or not eye.get('strength',0)>0:
        return 'inactive_input'
    return 'enabled'


def readback(unreal, face):
    """Look up named slots and inherited instance values, independently per eye."""
    names = list(map(str,face.get_material_slot_names()))
    library = unreal.MaterialEditingLibrary
    def read(name):
        try:
            return unreal.SystemLibrary.get_console_variable_int_value(name)
        except (AttributeError,RuntimeError,TypeError):
            return None
    renderer = {k:read(k) for k in CVARS}
    quality = read('r.MaterialQualityLevel')
    eyes = {}
    for side,name in SLOTS.items():
        eye = eyes[side] = {}
        if names.count(name)!=1:
            eye['status']='missing_or_ambiguous'
            continue
        try:
            slot = names.index(name)
            mat = face.get_material(slot)
            dynamic = isinstance(mat,unreal.MaterialInstanceDynamic)
            parent = mat.get_editor_property('parent') if dynamic else mat
            # A private preview of an already dynamic material can inherit
            # its switches through another MID.
            for _ in range(8):
                if not isinstance(parent,unreal.MaterialInstanceDynamic):
                    break
                parent = parent.get_editor_property('parent')
            master = mat.get_base_material()
            eye.update(slot=slot,master=master.get_path_name(),parent=parent.get_path_name())
            if eye['master']==MASTER:
                switches = {str(k):library.get_material_instance_static_switch_parameter_value(parent,k)
                            for k in library.get_static_switch_parameter_names(parent)
                            if str(k) in ('Use Custom Iris','Bake Iris ON')}
                texture = (mat.get_texture_parameter_value('Iris Normal') if dynamic else
                           library.get_material_instance_texture_parameter_value(mat,'Iris Normal'))
                value = (mat.get_scalar_parameter_value('Iris Normal Strength') if dynamic else
                         library.get_material_instance_scalar_parameter_value(mat,'Iris Normal Strength'))
                eye.update(map=bool(texture),strength=float(value) if math.isfinite(value) else 0.,
                           custom=switches.get('Use Custom Iris'),baked=switches.get('Bake Iris ON'))
            eye['status']=route(renderer,quality,eye)
        except (AttributeError,RuntimeError,ValueError,TypeError):
            eye['status']='unreadable'
    return dict(renderer=renderer,material_quality=quality,eyes=eyes)


def checked(snapshot, experiment, live):
    """Join the two independent controls and the five-position catchlight sweep.

    The host verifies the native capture hashes and original lens. Never borrow
    an optical pass from a different setting, eye, pose or light source.
    """
    import hashlib
    import json
    digest=hashlib.sha256(json.dumps({k:v for k,v in experiment.items() if k!='digest'},
                                     sort_keys=True,allow_nan=False).encode()).hexdigest()
    if digest!=experiment['digest'] or live['proof']!=digest:
        raise ValueError('Different iris measurement')
    if live['renderer']!=snapshot['renderer'] or live['material_quality']!=snapshot['material_quality']:
        raise ValueError('Renderer changed during readback')
    cases = experiment['checks']
    if any(set(source)!=set(SLOTS) for source in (cases,snapshot['eyes'],live['eyes'])):
        raise ValueError('Expected independent left and right eye checks')
    coverage = experiment['coverage']
    paired = (coverage['frames']>=84 and coverage['eyes']==2 and coverage['lights']==2 and
              coverage['positions']>=5 and coverage['returns']>=3)
    result = {}
    for side,eye in snapshot['eyes'].items():
        support = live['eyes'][side]
        case = cases[side]
        lights = case['lights']
        def responds(light):
            data=light['enabled']
            return (light['disabled_null'] and light['isolated'] and data['glints']=='stable'
                    and (light['disabled_glints']=='stable' or light['disabled_without_first_null'] is True)
                    and all(data[control][band]=='broad' and data[control]['sclera']=='hold'
                            for control in ('stock','zero') for band in ('fibres','short_band')))
        controlled = (paired and case['verified'] and case['motion']=='smooth' and
                      set(lights)=={'primary','oblique'} and all(map(responds,lights.values())))
        active = (controlled and support['matching_material'] and support['verified']
                  and snapshot['renderer']==experiment['renderer'] and eye['status']=='enabled'
                  and eye['strength']==support['strength'])
        result[side]=dict(route=eye['status'],controls=controlled,active=active,
                          tested_setup=active and live['matching_measured_setup'] and live['matching_camera'])
    return dict(proof=digest,renderer=snapshot['renderer'],material_quality=snapshot['material_quality'],eyes=result)
