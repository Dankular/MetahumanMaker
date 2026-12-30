"""One MetaHuman material binding for the Unreal editor and Blender live review.

Use native refraction once. All scales are relative to the authored values of
the current material instance. Vein opacity is absolute. Never edit an asset.
"""
import math

SLOTS = {
    'head_shader_shader': 'head',
    'eyeLeft_shader_shader': 'left',
    'eyeRight_shader_shader': 'right',
    'eyeshell_shader_shader': 'shell',
    'eyeEdge_shader_shader': 'tear',
}
# The same control can drive several physical channels on different materials.
SCALARS = {
    'head': {
        'scatter': ('Scatter Distance Global Multiply',),
        'specular': ('Specular Global Multiply',),
        'lip': ('Specular Face Oral Lip Upper', 'Specular Face Oral Lip Lower'),
        'rough': ('Roughness Global Multiply',),
        'pore': ('Normal Global Strength',),
    },
    'eye': {
        'wet': ('Fake Reflection Intensity', 'Cornea Roughness'),
        'iris': ('Iris Scale',),
        'iris_saturation': ('Iris Global Saturation',),
        'pupil': ('Pupil Dilation',),
        'veins': ('Sclera Irritation Veins Opacity',),
        'wrap': ('Sclera Transmission Spread',),
        'depth': ('Refraction Depth Scale',),
        'softness': ('Corneal Limbus Softness', 'Limbal Ring Softness'),
        'caustics': ('Caustics Compensation Basecolor Multiply',),
        'shadow': ('Sclera Corner Size', 'Fake AO Strength'),
    },
    'shell': {'shadow': ('ShadowMultiply',)},
    'tear': {'tear': ('Opacity',)},
}
VECTORS = {
    'head': {'tone': ('Basecolor Global Multiply',),
             'eyelid': ('Basecolor Face Orbital Eyelids Upper',)},
    'eye': {'sclera': ('Sclera Color Multiply',), 'ring': ('Limbal Ring Color (Mult)',)},
}
CONTROLS = frozenset(k for table in (SCALARS, VECTORS) for row in table.values() for k in row)


def _motion_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _motion_number(value):
    return type(value) in (float,int) and math.isfinite(value)


def _motion_gains(values):
    if not isinstance(values,dict) or set(values)-{'L','R'}:
        raise ValueError('Unknown cheek motion control')
    if any(not _motion_number(v) or not .9<=v<=1.1 for v in values.values()):
        raise ValueError('Unsafe smile gain')
    return values.copy()


def motion_profile(fit):
    """Read only measured, reversible responses for this exact child and skin.

    An absent or unresolved calibration leaves the normal and roughness
    drivers at their authored response. Never promote a parent measurement.
    """
    response = fit.get('evidence',{}).get('motion_response')
    if not response or response.get('status')!='measured' or not response.get('calibrated'):
        return {}
    dna = fit.get('dna')
    version = fit.get('materials',{}).get('version')
    if (not all(_motion_hash(v) for v in (dna,version,response.get('source')))
            or response.get('dna')!=dna or response.get('version')!=version):
        raise ValueError('Motion evidence belongs to another DNA or surface')
    gains = _motion_gains(response['calibrated'])
    for side in gains:
        support = response.get('coverage',{}).get(side,{})
        tests = response.get('checks',{}).get(side,{})
        if (support.get('native')!=2 or set(support.get('heldout',()))!={'0.375','0.625'}
                or set(tests)!={'direct','angled'}):
            raise ValueError('Incomplete smile coverage')
        for test in tests.values():
            before,after = test.get('before'),test.get('after')
            if (test.get('status')!='closer' or not _motion_number(test.get('release'))
                    or test['release']!=0. or not _motion_number(before)
                    or not _motion_number(after) or not 0.<=after<before):
                raise ValueError('Unconfirmed or irreversible smile response')
    return dict(dna=dna,version=version,gains=gains)


def motion_weights(raw,profile):
    """Multipliers for the existing pull, dimple and paired residual on each cheek.

    The calibrated pose is half of 0.48 pull plus 0.38 dimple. A compact
    smooth envelope vanishes at quarter and three-quarter amplitude and
    when the two controls separate. It never writes animation channels.
    """
    if not profile:
        return {}
    if not all(_motion_hash(profile.get(k)) for k in ('dna','version')):
        raise ValueError('Missing motion identity')
    def bell(delta,span):
        x = max(0.,1.-abs(delta)/span)
        return x*x*(3.-2.*x)
    weights = {}
    for side,gain in _motion_gains(profile.get('gains')).items():
        pull,dimple = 'mouthCornerPull'+side,'mouthDimple'+side
        x,y = raw.get(pull,0.),raw.get(dimple,0.)
        if not all(_motion_number(v) and 0.<=v<=1. for v in (x,y)):
            raise ValueError('Invalid smile controls')
        x,y = x/.48,y/.38
        blend = bell(min(x,y)-.5,.25)*bell(x-y,.12)
        if blend>1.e-6 and gain!=1.:
            for name in (pull,dimple,'pullDimple'+side):
                weights[name] = 1.+blend*(gain-1.)
    return weights


def validate(values):
    if not isinstance(values, dict) or set(values) - CONTROLS:
        raise ValueError('Unknown portrait material control')
    for key, value in values.items():
        limit = 1 if key == 'veins' else 5
        channels = value if key == 'tone' else (value,)
        if (not isinstance(channels, (list, tuple)) or len(channels) != (3 if key == 'tone' else 1)
                or any(type(v) not in (int, float) or not 0 <= v <= limit for v in channels)):
            raise ValueError('Invalid portrait value for ' + key)


def _kind(role):
    return 'eye' if role in ('left', 'right') else role


def slots(face, values, include_lods=False):
    """Resolve named slots, requiring both eyes even when the mesh is reordered."""
    validate(values)
    required = {role for role in SLOTS.values()
                if any(values.keys() & table.get(_kind(role), {}).keys() for table in (SCALARS, VECTORS))}
    indices = {}
    for i, name in enumerate(map(str, face.get_material_slot_names())):
        role = SLOTS.get(name)
        if role in required:
            if role in indices:
                raise ValueError('Ambiguous portrait slot ' + role)
            indices[role] = i
        elif include_lods and 'head' in required and name.startswith('head_LOD'):
            indices[name] = i
    if missing := required - indices.keys():
        raise ValueError('Missing portrait slots ' + ', '.join(sorted(missing)))
    return indices


def _scalar(key, name, old, factor):
    if key == 'veins':
        return factor
    if key == 'depth':
        return (old or 1.) * factor
    if name == 'Cornea Roughness':
        return old / max(.5, math.sqrt(factor))
    return old * factor


def _rgba(value):
    return value.r, value.g, value.b, value.a


def _verify(got, expected):
    return all(math.isclose(a, b, rel_tol=1.e-5, abs_tol=1.e-6)
               for a, b in zip(got, expected, strict=True))


def apply(unreal, face, values, baseline, *, shared=(), include_lods=False):
    """Apply one batch to private dynamic instances with readback and rollback.

    Baselines belong to a single actor session. The caller retains them across
    edits and discards them when releasing the preview. LOD fallbacks may expose
    fewer parameters than the primary head.
    """
    pending = []
    lib = unreal.MaterialEditingLibrary
    seen = set()
    for role, index in slots(face, values, include_lods).items():
        mat = face.get_material(index)
        optional = role.startswith('head_LOD')
        if not isinstance(mat, unreal.MaterialInstanceDynamic) or mat in shared or mat in seen:
            if optional:
                continue
            raise ValueError('Expected independent dynamic material for ' + role)
        seen.add(mat)
        kind = 'head' if optional else _kind(role)
        for vector, table in ((False, SCALARS), (True, VECTORS)):
            names = (lib.get_vector_parameter_names if vector else lib.get_scalar_parameter_names)(mat)
            available = set(map(str, names))
            for key, parameters in table.get(kind, {}).items():
                if key not in values:
                    continue
                for name in parameters:
                    if name not in available:
                        if optional:
                            continue
                        raise ValueError(f'{role} lacks {name}')
                    ref = (mat.get_path_name(), name)
                    read = mat.get_vector_parameter_value if vector else mat.get_scalar_parameter_value
                    write = mat.set_vector_parameter_value if vector else mat.set_scalar_parameter_value
                    before = read(name)
                    original = baseline.get(ref, before)
                    factor = values[key]
                    if vector:
                        rgb = factor if key == 'tone' else (factor,) * 3
                        expected = (*[x*y for x,y in zip(_rgba(original)[:3], rgb, strict=True)], original.a)
                        target = unreal.LinearColor(*expected)
                    else:
                        target = _scalar(key, name, original, factor)
                        expected = (target,)
                    if not all(math.isfinite(x) for x in expected):
                        raise ValueError('Non-finite material value for ' + name)
                    pending.append((role, ref, before, read, write, vector, target, expected))
    edits = []
    result = {}
    try:
        for role, ref, before, read, write, vector, target, expected in pending:
            name = ref[1]
            edits.append((write, name, before))
            write(name, target)
            value = read(name)
            actual = _rgba(value) if vector else (value,)
            if not _verify(actual, expected):
                raise RuntimeError(f'{role} failed material readback for {name}')
            result.setdefault(role, {})[name] = list(actual) if vector else value
    except Exception:
        for write, name, before in reversed(edits):
            write(name, before)
        raise
    for _, ref, before, *_ in pending:
        baseline.setdefault(ref, before)
    return result


def fabric(u, state, subject, detail=1.,fuzz=1.,roughness=1.,stitch=0.,tint=None,bottom=None):
    """Preserve the garment's knit, tangent-space detail, seam masks and AO."""
    if not hasattr(state,'_portrait_cloth'):
        state._portrait_cloth = {}
    count = 0
    seen = set()
    for cloth in subject.get_components_by_class(u.MeshComponent):
        if 'Cloth' not in cloth.get_class().get_name():
            continue
        for mat in cloth.get_materials():
            if not mat or mat in seen:continue
            seen.add(mat)
            if isinstance(mat,u.MaterialInstanceDynamic) and '_Short' in mat.get_name():
                for name in ('diffuse_color_1','diffuse_color_2','B_diffuse_color_1'):
                    old = state._portrait_cloth.setdefault((mat.get_path_name(),name),mat.get_vector_parameter_value(name))
                    mat.set_vector_parameter_value(name,u.LinearColor(*bottom,1.) if bottom else old)
            if not isinstance(mat,u.MaterialInstanceDynamic) or '_Shirt' not in mat.get_name():
                continue
            params = {str(n) for n in u.MaterialEditingLibrary.get_scalar_parameter_names(mat)}
            for name,mult in {'DetailTex_NormalStrength':detail,'B_DetailTex_NormalStrength':detail,
                              'pilling_normal_strength':detail,'A_FuzzAmount':fuzz,'B_FuzzAmount':fuzz,
                              'RoughnessMap_MultValue':roughness,'B_RoughnessMap_MultValue':roughness,
                              'normal_CustomStitch_strength':1.}.items():
                if name in params:
                    old = state._portrait_cloth.setdefault((mat.get_path_name(),name),mat.get_scalar_parameter_value(name))
                    mat.set_scalar_parameter_value(name,old*mult+(stitch if 'Stitch' in name else 0))
            for name in ('diffuse_color_1','diffuse_color_2','B_diffuse_color_1'):
                old = state._portrait_cloth.setdefault((mat.get_path_name(),name),mat.get_vector_parameter_value(name))
                mat.set_vector_parameter_value(name,u.LinearColor(*tint,1.) if tint else old)
            count += 1
    state._fabric_look = dict(detail=detail,fuzz=fuzz,roughness=roughness,stitch=stitch,tint=tint,bottom=bottom)
    return count


def mount_fields(unreal, face, live, base, version, digest, candidate, source, create_target, draw):
    """Mount only attested fields for this UV layout on the current dynamic preview."""
    import hashlib
    import json
    from pathlib import Path
    import re
    if live.get('portrait_fields') or live.get('source_dna') != source:
        raise ValueError('Release the previous skin or verify the source character')
    if not re.fullmatch('[a-f0-9]{64}', version):
        raise ValueError('Invalid portrait material version')
    root = Path(base).resolve()
    directory = (root / version).resolve()
    if directory.parent != root or directory.name != version:
        raise ValueError('Unexpected material location')

    def check(file, sha):
        path = (directory / file).resolve()
        if path.parent != directory or path.name != file or not path.is_file():
            raise ValueError('Missing portrait field ' + file)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('Changed portrait field ' + file)
        return path

    recipe = json.loads(check('receipt.json', digest).read_text(encoding='utf-8'))
    inputs = recipe['inputs']
    if (inputs['dna'] != candidate or inputs['parent'] != source or
            inputs['microstructure'] != (live.get('microstructure') or {}).get('version')):
        raise ValueError('Portrait materials belong to a different character or relief set')
    fields = recipe['fields']
    library = unreal.RenderingLibrary
    def load(name):
        item = fields[name]
        path = check(name + '.exr', item['sha256'])
        if path.name != item['file']:
            raise ValueError('Unexpected portrait map role')
        texture = library.import_file_as_texture2d(face.get_world(), path.as_posix())
        if (not texture or texture.blueprint_get_size_x() != 1024 or texture.blueprint_get_size_y() != 1024
                or texture.get_editor_property('virtual_texture_streaming')):
            raise ValueError('Use a resident 1024 square portrait map')
        return texture

    handles = []
    wet, dry = load('lip_wet'), load('lip_dry')
    installed = []
    held = {}
    indices = slots(face, {'iris':1.})
    materials = {side:face.get_material(indices[role]) for side,role in [('L','left'),('R','right')]}
    if (materials['L'] == materials['R'] or
            not all(isinstance(m, unreal.MaterialInstanceDynamic) for m in materials.values())):
        raise ValueError('An independent dynamic material is required for each eye')
    try:
        # Keep both originals for an incomplete pair or an unsupported texture layout.
        for channel, parameter in [('iris_normal','Iris Normal'), ('wet','Sclera Normal'),
                                   ('vessel','Sclera Basecolor')]:
            pair = {side:channel + '.' + side for side in 'LR'}
            if not all(name in fields for name in pair.values()):
                held[channel] = 'incomplete pair'
                continue
            pending = []
            for side, role in [('L','left'), ('R','right')]:
                name = pair[side]
                mat = materials[side]
                info = fields[name]
                old = mat.get_texture_parameter_value(parameter)
                if not old:
                    held[channel] = 'missing native ' + parameter
                    break
                if channel != 'iris_normal':
                    if info['parameter'] != parameter or info['slot'] != indices[role]:
                        raise ValueError('Mislabeled eye field ' + name)
                    if old.get_path_name() != info['prior']:
                        held[channel] = 'different native source in ' + side
                        break
                pending.append((name, mat, old))
            if len(pending) != 2:
                continue
            for name, mat, old in pending:
                texture = load(name)
                target = create_target()
                if not target:
                    raise RuntimeError('No linear render target for ' + name)
                handles.append((mat, parameter, old, target))
                draw(target, texture, [])
                mat.set_texture_parameter_value(parameter, target)
                if mat.get_texture_parameter_value(parameter) != target:
                    raise RuntimeError('Eye texture override failed for ' + name)
                installed.append(name)
        if 'bent' in fields:
            info = fields['bent']
            head = live['mats']['']
            base = head
            while isinstance(base, unreal.MaterialInstanceDynamic):
                base = base.get_editor_property('parent')
            switch = unreal.MaterialEditingLibrary.get_material_instance_static_switch_parameter_value
            slot = 'Bent Normal'
            old = head.get_texture_parameter_value(slot)
            index = slots(face, {'rough':1.})['head']
            if (not info.get('prior') or info.get('parameter')!=slot or info.get('slot')!=index or
                    face.get_material(index)!=head or not isinstance(head,unreal.MaterialInstanceDynamic)):
                held['bent'] = 'unregistered visibility source'
            elif (not old or old.get_path_name()!=info['prior'] or old.get_editor_property('srgb')
                    or old.get_editor_property('virtual_texture_streaming')
                    or not isinstance(base,unreal.MaterialInstanceConstant)
                    or not switch(base,'Use Bent Normal') or switch(base,'Use Virtual Texture')):
                held['bent'] = 'different head visibility sampler'
            else:
                texture = load('bent')
                target = create_target()
                if not target:
                    raise RuntimeError('No linear visibility target')
                handles.append((head,slot,old,target))
                draw(target,texture,[])
                head.set_texture_parameter_value(slot,target)
                if head.get_texture_parameter_value(slot)!=target:
                    raise RuntimeError('Head visibility binding failed')
                installed.append('bent')
        live['maps'].update(maker_lip_wet=wet, maker_lip_dry=dry)
        live['portrait_fields'] = dict(version=version, handles=handles,
            installed=['lip_wet', 'lip_dry', *installed], held=held, source=digest)
    except Exception:
        _release(unreal, handles)
        raise


def _release(unreal, handles):
    for mat, slot, before, target in reversed(handles):
        if unreal.SystemLibrary.is_valid(mat) and mat.get_texture_parameter_value(slot) == target:
            mat.set_texture_parameter_value(slot, before)
        if unreal.SystemLibrary.is_valid(target) and (not unreal.SystemLibrary.is_valid(mat)
                or mat.get_texture_parameter_value(slot) != target):
            unreal.RenderingLibrary.release_render_target2d(target)


def release_fields(unreal, live):
    saved = live.pop('portrait_fields', None)
    if saved:
        _release(unreal, saved['handles'])
        for key in ('maker_lip_wet', 'maker_lip_dry'):
            live['maps'].pop(key, None)


def check_fields(live):
    data = live['portrait_fields']
    for mat, slot, _, target in data['handles']:
        if mat.get_texture_parameter_value(slot) != target:
            raise RuntimeError('A fitted portrait field was replaced: ' + slot)
    key = ('', 'Roughness')
    weights = dict(live['previous'][key])
    if (any(weights.get(k, 0.) <= 0. for k in ('maker_lip_wet', 'maker_lip_dry'))
            or live['mats'][''].get_texture_parameter_value('Roughness') != live['targets'][key]):
        raise RuntimeError('The fitted lip roughness was replaced')
    return {k:v for k,v in data.items() if k != 'handles'}



def bind_groom(u, groom, target, *, source=None):
    """Build a transient binding. Transfer roots only for a different verified rest mesh."""
    if not groom or not target or source == target:
        raise ValueError('Provide a groom and a distinct target for transfer')
    if source and not u.SystemLibrary.is_valid(source):
        raise ValueError('The source face has been unloaded')
    binding = u.new_object(u.GroomBindingAsset)
    binding.groom = groom
    if source:
        binding.source_skeletal_mesh = source
    binding.target_skeletal_mesh = target
    binding.num_interpolation_points = 100
    binding.build(u.OnGroomBindingAssetBuildComplete())
    if (binding.groom != groom or binding.target_skeletal_mesh != target or
            binding.source_skeletal_mesh != source):
        raise RuntimeError('Groom transfer lost its source or target mesh')
    return binding


def groom_state(u, face, components, *, source=None):
    """Read back native component visibility, target identity and strand counts."""
    target = face.get_editor_property('skeletal_mesh_asset')
    result = {}
    for name, component in components.items():
        if not component or not component.is_visible() or component.get_attach_parent() != face:
            raise RuntimeError('Missing fitted groom ' + name)
        binding = component.binding_asset
        if (not binding or binding.target_skeletal_mesh != target or
                binding.source_skeletal_mesh != source or binding.groom != component.groom_asset):
            raise RuntimeError('Groom is bound to another face ' + name)
        groups = component.groom_asset.get_editor_property('hair_groups_info')
        count = sum(int(group.get_editor_property('num_curves')) for group in groups)
        if not count:
            raise RuntimeError('Empty fitted groom ' + name)
        result[name] = dict(curves=count, transferred=source is not None, visible=True)
    return result


def composite(u, world, target, source, layers):
    """Composite signed, linear RGB deltas. Preserve the underlying native map."""
    rl = u.RenderingLibrary
    canvas,extent,ctx=rl.begin_draw_canvas_to_render_target(world,target)
    zero,one=u.Vector2D(0.,0.),u.Vector2D(1.,1.)
    try:
        canvas.draw_texture(source,zero,extent,zero,one,blend_mode=u.BlendMode.BLEND_OPAQUE)
        for tex,gain in layers:
            if abs(gain)<.00001:continue
            canvas.draw_texture(tex,zero,extent,zero,one,u.LinearColor(gain,gain,gain,1.),u.BlendMode.BLEND_ADDITIVE)
    finally:
        rl.end_draw_canvas_to_render_target(world,ctx)
