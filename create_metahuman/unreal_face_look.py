"""Private live skin response previews for the assembled-face review session."""
import json,math,runpy,uuid
from pathlib import Path

NORMAL='Normal Global Strength Post-Bake'
EDITABLE='Normal Global Strength'
MICRO='Micro Skin Normal Strength'


def face_component(unreal,actor):
    return next(c for c in actor.get_components_by_class(unreal.SkeletalMeshComponent) if c.get_name()=='Face')


def uniforms(unreal,material):
    lib=unreal.MaterialEditingLibrary;dynamic=isinstance(material,unreal.MaterialInstanceDynamic);base=isinstance(material,unreal.Material)
    def scalar(name):return material.get_scalar_parameter_value(name) if dynamic else lib.get_material_default_scalar_parameter_value(material,name) if base else lib.get_material_instance_scalar_parameter_value(material,name)
    def vector(name):
        v=material.get_vector_parameter_value(name) if dynamic else lib.get_material_default_vector_parameter_value(material,name) if base else lib.get_material_instance_vector_parameter_value(material,name)
        return [float(v.r),float(v.g),float(v.b),float(v.a)]
    def texture(name):
        t=material.get_texture_parameter_value(name) if dynamic else lib.get_material_default_texture_parameter_value(material,name) if base else lib.get_material_instance_texture_parameter_value(material,name)
        return t.get_path_name() if t else None
    return dict(scalars={str(n):scalar(n) for n in lib.get_scalar_parameter_names(material)},vectors={str(n):vector(n) for n in lib.get_vector_parameter_names(material)},textures={str(n):texture(n) for n in lib.get_texture_parameter_names(material)})


def stable(values):
    return {kind:{key:value for key,value in rows.items() if not key.startswith(('head_wm','head_cm'))} for kind,rows in values.items()}


def info(unreal,actor):
    face=face_component(unreal,actor);names=list(map(str,face.get_material_slot_names()))
    if names.count('head_shader_shader')!=1:return None
    index=names.index('head_shader_shader');material=face.get_material(index)
    if not material:return None
    values=uniforms(unreal,material)
    key = NORMAL if NORMAL in values['scalars'] else EDITABLE
    if key not in values['scalars']:return None
    return dict(index=index,material=material.get_path_name(),normal_key=key,normal=values['scalars'][key],micro=values['scalars'].get(MICRO),uniforms=values)


def objects(unreal):
    if not hasattr(unreal,'_cm_face_look_objects'):unreal._cm_face_look_objects={}
    return unreal._cm_face_look_objects


def _portrait():
    return runpy.run_path(str(Path(__file__).with_name('unreal_portrait.py')))


def _private(unreal, actor, original, values):
    parent = original
    while isinstance(parent, unreal.MaterialInstanceDynamic):
        parent = parent.get_editor_property('parent')
    material = unreal.MaterialLibrary.create_dynamic_material_instance(actor.get_world(), parent)
    if not material:
        raise RuntimeError('Could not create a private material preview')
    for key, value in values['scalars'].items():
        material.set_scalar_parameter_value(key, value)
    for key, value in values['vectors'].items():
        material.set_vector_parameter_value(key, unreal.LinearColor(*value))
    for key, path in values['textures'].items():
        if path:
            texture = unreal.find_object(None, path) or unreal.load_asset(path)
            if not texture:
                raise ValueError('Missing source texture for ' + key)
            material.set_texture_parameter_value(key, texture)
    return material


def _check_eyes(unreal, actor, state):
    face = face_component(unreal, actor)
    held = objects(unreal)[state['origin']]
    for index, (_, preview, expected) in held.get('eyes', {}).items():
        if face.get_material(index) != preview or stable(uniforms(unreal, preview)) != expected:
            raise ValueError('Eye material changed outside this review. Retain the artist edits before restoring.')


def guard(unreal,actor,state):
    look=state.get('look')
    if not look:return
    actual=info(unreal,actor)
    if state['origin'] not in objects(unreal) or not actual or actual['material']!=look['preview_material'] or stable(actual['uniforms'])!=look['expected_uniforms']:raise ValueError('Skin material changed outside this review; retain the later artist edits before restoring or saving')
    _check_eyes(unreal, actor, state)


def checkpoint(unreal,actor,state):
    face=face_component(unreal,actor)
    return dict(overrides=list(face.get_editor_property('override_materials')),look=json.loads(json.dumps(state.get('look'))),held=objects(unreal).get(state['origin']),info=info(unreal,actor))


def assign_overrides(unreal,face,values):
    """Restore slots without reconstructing the actor's Blueprint components."""
    values=list(values);previous=list(face.get_editor_property('override_materials'))
    # SetMaterial updates render state. An editor property notification can run
    # construction scripts and destroy the components held by the live review.
    for index in range(max(len(previous),len(values))):
        face.set_material(index,values[index] if index<len(values) else None)
    face.set_editor_property('override_materials',values,
        notify_mode=unreal.PropertyAccessChangeNotifyMode.NEVER)


def rollback(unreal,actor,state,snapshot):
    face=face_component(unreal,actor);assign_overrides(unreal,face,snapshot['overrides']);state['look']=snapshot['look']
    if snapshot['held']:
        objects(unreal)[state['origin']]=snapshot['held'];material=snapshot['held']['preview']
        for key in [snapshot['info']['normal_key'],MICRO]:
            value=snapshot['info']['uniforms']['scalars'].get(key)
            if value is not None:material.set_scalar_parameter_value(key,value)
    else:objects(unreal).pop(state['origin'],None)


def restore(unreal,actor,state):
    if not state.get('look'):return
    guard(unreal, actor, state)
    look = state['look']
    held = objects(unreal)[state['origin']]
    face = face_component(unreal, actor)
    face.set_material(look['index'], held['before_override'])
    for index, (previous, _, _) in held.get('eyes', {}).items():
        face.set_material(index, previous)
    values = list(face.get_editor_property('override_materials'))
    while len(values)>look['before_array_length'] and values[-1] is None:values.pop()
    assign_overrides(unreal,face,values);state['look']=None;objects(unreal).pop(state['origin'],None)


def _skin(unreal,actor,state,values):
    if values is None:restore(unreal,actor,state);return
    if not isinstance(values,dict) or set(values)-{'normal','micro'} or 'normal' not in values or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=(2 if k=='normal' else 4) for k,v in values.items()):raise ValueError('Choose surface detail from 0 to 2 and micro skin from 0 to 4')
    current=info(unreal,actor)
    if not current or ('micro' in values and current['micro'] is None):raise ValueError('This head shader does not expose the requested native skin controls')
    if not state.get('look'):
        face = face_component(unreal, actor)
        original = face.get_material(current['index'])
        material = _private(unreal, actor, original, current['uniforms'])
        before=list(face.get_editor_property('override_materials'));objects(unreal)[state['origin']]=dict(before_material=original,before_override=before[current['index']] if current['index']<len(before) else None,preview=material)
        state['look']=dict(index=current['index'],before_array_length=len(before),before_uniforms=stable(current['uniforms']),preview_material=material.get_path_name());face.set_material(current['index'],material)
    material=objects(unreal)[state['origin']]['preview'];material.set_scalar_parameter_value(current['normal_key'],float(values['normal']))
    if 'micro' in values:material.set_scalar_parameter_value(MICRO,float(values['micro']))
    state['look']['expected_uniforms']=stable(uniforms(unreal,material));state['look']['values']=dict(values)


def apply(unreal, actor, state, values):
    # The dispatcher's checkpoint covers the whole operation, including the
    # native playback update that follows it. Keep prior previews untouched.
    if values is not None and not isinstance(values, dict):
        raise ValueError('Invalid native look settings')
    controls = values.get('portrait') if values else None
    makeup = values.get('makeup') if values else None
    if controls is not None:
        _portrait()['validate'](controls)
    previous = state.get('look') or {}
    if previous.get('portrait') or controls or previous.get('makeup') or makeup:
        restore(unreal, actor, state)
    _skin(unreal, actor, state, None if values is None else {k:v for k,v in values.items() if k not in ('portrait', 'makeup')})
    if makeup:
        api = runpy.run_path(str(Path(__file__).with_name('portrait_makeup.py')))
        held = objects(unreal)[state['origin']]
        target, applied = api['preview'](unreal, face_component(unreal,actor),
                                         held['preview'], makeup, _portrait()['composite'])
        held['makeup_target'] = target
        state['look'].update(makeup=makeup, makeup_readback=applied,
                             expected_uniforms=stable(uniforms(unreal, held['preview'])))
    if not controls:
        return
    face = face_component(unreal, actor)
    held = objects(unreal)[state['origin']]
    api = _portrait()
    eyes = {}
    overrides = list(face.get_editor_property('override_materials'))
    for role, index in api['slots'](face, controls).items():
        if role == 'head':
            continue
        source = face.get_material(index)
        mat = _private(unreal, actor, source, uniforms(unreal, source))
        previous = overrides[index] if index < len(overrides) else None
        face.set_material(index, mat)
        eyes[index] = (previous, mat)
    receipt = api['apply'](unreal, face, controls, {})
    held['eyes'] = {i: (old, mat, stable(uniforms(unreal, mat))) for i,(old,mat) in eyes.items()}
    state['look'].update(portrait=controls, readback=receipt,
                         expected_uniforms=stable(uniforms(unreal, held['preview'])))


def blueprint(unreal,actor):
    cls=actor.get_class();path=cls.get_path_name()
    bp=unreal.load_asset(path.removesuffix('_C')) if path.startswith('/Game/') and path.endswith('_C') else None
    if not isinstance(bp,unreal.Blueprint) or bp.generated_class()!=cls:raise ValueError('Saving skin tuning requires a saved project character blueprint')
    return bp


def saved_preflight(unreal,actor,state):
    guard(unreal,actor,state)
    if not state.get('look'):raise ValueError('Preview a skin adjustment before saving')
    if NORMAL not in state['look']['before_uniforms']['scalars']:
        raise ValueError('The editable shader supports temporary tuning. Assemble the character before saving.')
    if state['look'].get('portrait') or state['look'].get('makeup'):
        raise ValueError('Disable the temporary portrait controls before saving normal tuning')
    bp=blueprint(unreal,actor);helper=runpy.run_path(str(Path(__file__).with_name('unreal_skin_normal_response.py')));face,index=helper['_face'](unreal,bp);material=face.get_material(index)
    if not isinstance(material,unreal.MaterialInstanceConstant) or stable(uniforms(unreal,material))!=state['look']['before_uniforms']:raise ValueError('The actor has separate skin edits; save those to its blueprint before saving this tuning')
    if bp.get_path_name().split('.')[0] in {p.get_path_name() for p in unreal.EditorLoadingAndSavingUtils.get_dirty_content_packages()}:raise ValueError('Save the character blueprint edits before saving skin tuning')
    return bp,material.get_path_name(),dict(state['look']['values'])


def save(unreal,bp,source,values):
    root=bp.get_path_name().split('.')[0].rsplit('/',1)[0];destination=root+'/Materials/MI_SkinLook_'+uuid.uuid4().hex[:12]
    return runpy.run_path(str(Path(__file__).with_name('unreal_skin_normal_response.py')))['apply'](bp,values['normal'],micro_strength=values.get('micro'),expected_material=source,destination=destination,retain_previous=True)


def undo(unreal,bp):return runpy.run_path(str(Path(__file__).with_name('unreal_skin_normal_response.py')))['restore'](bp)


def undo_preflight(unreal,actor,bp):
    helper=runpy.run_path(str(Path(__file__).with_name('unreal_skin_normal_response.py')));template,index=helper['_face'](unreal,bp);current=info(unreal,actor)
    if not current or stable(current['uniforms'])!=stable(uniforms(unreal,template.get_material(index))):raise ValueError('Retain the actor\'s separate skin edits before undoing saved tuning')
    if bp.get_path_name().split('.')[0] in {p.get_path_name() for p in unreal.EditorLoadingAndSavingUtils.get_dirty_content_packages()}:raise ValueError('Save the character blueprint edits before undoing skin tuning')


def attach_saved(unreal,actor,bp):
    helper=runpy.run_path(str(Path(__file__).with_name('unreal_skin_normal_response.py')));template,index=helper['_face'](unreal,bp);face_component(unreal,actor).set_material(index,template.get_material(index))


def undo_available(unreal,actor):
    try:return bool(unreal.EditorAssetLibrary.get_metadata_tag(blueprint(unreal,actor),'CreateMetaHuman.SkinNormalResponse'))
    except ValueError:return False
