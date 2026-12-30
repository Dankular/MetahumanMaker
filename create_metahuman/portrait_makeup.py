"""Layer per-person makeup on a verified neutral UV texture in the editor.

The host provides its active map stack and redraw callback. Inputs are
already verified textures paired with their source digests. Nothing is saved.
"""
import math
import re
import json
import hashlib
from pathlib import Path

GROUP = {
    "lipUpper": "lips",
    "lipLower": "lips",
    "linerL": "liner",
    "linerR": "liner",
    "wingL": "wings",
    "wingR": "wings",
    "browL": "brows",
    "browR": "brows",
}
TAG = "_character_makeup"
EYE_VARIANTS = {"lowerL", "lowerR", "sweepL", "sweepR"}


def weights(plan, settings, zones):
    variants = plan.get("schema") == "native-makeup-v4"
    allowed = set(GROUP) | EYE_VARIANTS if variants else set(GROUP)
    if not isinstance(zones, dict) or not set(zones) <= allowed:
        raise ValueError("Unknown makeup region")
    for value in [*settings.values(), *zones.values()]:
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Makeup weights must be in [0,1]")
    weights = {}
    for name, row in plan["regions"].items():
        if "skip" in row or (variants and name in EYE_VARIANTS):
            continue
        gain = float(settings[GROUP[name]] * zones.get(name, 1.0))
        if gain > 0.0005:
            weights[name] = gain
    if variants:
        for side in "LR":
            lower, wing, sweep = (name + side for name in ("lower", "wing", "sweep"))
            amount = settings["liner"] * zones.get(lower, 0.0)
            if amount > 0.0005 and "skip" not in plan["regions"][lower]:
                weights[lower] = amount
            mix = zones.get(sweep, 0.0)
            if mix and wing in weights and "skip" not in plan["regions"][sweep]:
                total = weights[wing]
                weights[sweep] = total * mix
                weights[wing] = total * (1.0 - mix)
                if not weights[wing]:
                    del weights[wing]
    return weights


def install(live, rows, weights, redraw, skin):
    """Add our own correction slots only. A failed redraw restores the prior stack."""
    old = live.get(TAG, {})
    base = live.get("corrections", {})
    maps = live["maps"]
    slots = {f"makeup_{name}_{rows[name][0]}": name for name in weights}
    kept = {key: v for key, v in base.items() if key not in old}
    if set(slots) & (set(maps) - set(old)):
        raise ValueError("Makeup slot collision")
    saved = {k: maps[k] for k in old if k in maps}
    try:
        for key in old:
            maps.pop(key, None)
        for key, name in slots.items():
            maps[key] = rows[name][1]
        live["corrections"] = {**kept, **{key: weights[name] for key, name in slots.items()}}
        live[TAG] = slots
        redraw()
        if slots:
            target = live["targets"].get(("", "Basecolor"))
            if not target or skin().get_texture_parameter_value("Basecolor") != target:
                raise RuntimeError("Makeup did not reach the live head material")
    except Exception:
        for key in slots:
            maps.pop(key, None)
        maps.update(saved)
        live["corrections"] = base
        live[TAG] = old
        redraw()
        raise
    return weights


def readback(live, skin):
    """Check that every requested layer survived the last pose or density update."""
    slots = live.get(TAG, {})
    if not slots:
        return {}
    key = ('', 'Basecolor')
    active = dict(live['previous'].get(key, ()))
    if skin().get_texture_parameter_value('Basecolor') != live['targets'][key]:
        raise RuntimeError('The head is using a different base color')
    if any(k not in active or k not in live['maps']
           or not math.isclose(active[k], live['corrections'][k], abs_tol=.00005)
           for k in slots):
        raise RuntimeError('Makeup was lost during the skin update')
    return {name:active[k] for k,name in slots.items()}


# All appearance sliders are relative to the registered shot, never the last preview.
TINTS = dict(lips='Lip colour', liner='Liner', wings='Wings', lower='Lower liner',
             brows='Brow pigment', blush='Cheek colour', wash='Eye colour wash',
             mark='Face marks', cleanup='Edge cleanup')
ZONES = dict(GROUP)
for _key, _channel in (('lower','lower'), ('sweep','wings'), ('blush','blush'),
                       ('wash','wash'), ('mark','mark'), ('halo','cleanup'), ('clear','cleanup')):
    for _side in 'LR':
        ZONES[_key + _side] = _channel


def adjust(fitted, controls):
    if set(controls) - set(TINTS) or set(fitted) - set(ZONES):
        raise ValueError('Unknown makeup channel')
    for value in [*fitted.values(), *controls.values()]:
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Use finite makeup weights from zero to one')
    return {k:v * controls.get(ZONES[k], 1.) for k,v in fitted.items()
            if v * controls.get(ZONES[k], 1.) > .0005}


def recipe(folder, plan, fitted, *, native_mesh):
    """Describe a verified set of signed UV fields without copying the character."""
    if not re.fullmatch('[a-f0-9]{64}', native_mesh):
        raise ValueError('A native face fingerprint is required')
    source = plan['schema']
    if source not in {f'native-makeup-v{i}' for i in range(1,5)}:
        raise ValueError('Unknown makeup fit')
    version = int(source[-1])
    layers = {}
    for key, (sha, amount) in fitted.items():
        if key not in ZONES or not re.fullmatch('[a-f0-9]{64}', sha):
            raise ValueError('Invalid makeup field')
        if key in GROUP or key in EYE_VARIANTS:
            if plan['regions'][key]['sha256'] != sha:
                raise ValueError('Different calibrated pigment ' + key)
            v = 3 if key in GROUP and version == 4 else version
            path = (f'v{v}/' if v > 1 else '') + key + '.exr'
        else:
            path = 'finish/' + sha + '.exr'
        layers[key] = dict(file=path, sha256=sha, weight=amount)
    doc = dict(schema='maker-makeup-1', native_mesh=native_mesh, layers=layers)
    fields(folder, doc)
    return doc


def fields(folder, doc):
    """Accept only flat signed EXR fields under the selected makeup folder."""
    root = Path(folder).resolve()
    if (doc['schema'] != 'maker-makeup-1' or not doc['layers'] or
            not re.fullmatch('[0-9a-f]{64}', doc['native_mesh'])):
        raise ValueError('Choose a Maker makeup fit')
    adjust({k:v['weight'] for k,v in doc['layers'].items()}, {})
    result = {}
    for key, row in doc['layers'].items():
        name = row['file']
        if not re.fullmatch(r'(?:(?:v[234]|finish)/)?[A-Za-z0-9_]{1,64}\.exr', name):
            raise ValueError('Invalid makeup field location')
        path = (root/name).resolve()
        if (not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 16*1024**2
                or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']):
            raise ValueError('Changed makeup field ' + key)
        result[key] = path
    return result


def mesh_digest(unreal, face):
    from array import array
    system = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    mesh = face.get_editor_property('skeletal_mesh_asset')
    points = system.get_mesh_data_for_conforming(mesh)[0][:24049]
    if len(points) != 24049:
        raise ValueError('Use the native fitted face LOD0')
    return hashlib.sha256(array('f', (v for p in points for v in (p.x,p.y,p.z))).tobytes()).hexdigest()


def preview(unreal, face, material, settings, composite):
    """Draw onto a private head material from its unmodified colour source."""
    src = Path(settings['file']).resolve()
    if src.suffix.lower() != '.json' or src.stat().st_size > 65536:
        raise ValueError('Select a makeup recipe')
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != settings['sha256']:
        raise ValueError('Reopen the updated makeup fit')
    doc = json.loads(raw)
    if doc['native_mesh'] != mesh_digest(unreal,face):
        raise ValueError('Choose makeup fitted to this native head')
    paths = fields(src.parent, doc)
    gains = adjust({k:v['weight'] for k,v in doc['layers'].items()}, settings['controls'])
    source = material.get_texture_parameter_value('Basecolor')
    if not source:
        raise ValueError('The head needs a base colour texture')
    if not gains:
        return None, gains
    rl, world = unreal.RenderingLibrary, face.get_world()
    maps = []
    for key, amount in gains.items():
        texture = rl.import_file_as_texture2d(world, paths[key].as_posix())
        if not texture or texture.blueprint_get_size_x() != 1024 or texture.blueprint_get_size_y() != 1024:
            raise ValueError('Invalid native makeup map ' + key)
        maps.append((texture, amount))
    target = rl.create_render_target2d(world, 1024, 1024, unreal.TextureRenderTargetFormat.RTF_RGBA16F)
    if not target:
        raise RuntimeError('No private makeup target')
    try:
        composite(unreal, world, target, source, maps)
        material.set_texture_parameter_value('Basecolor', target)
        if material.get_texture_parameter_value('Basecolor') != target:
            raise RuntimeError('Makeup target did not reach the live head')
    except Exception:
        material.set_texture_parameter_value('Basecolor', source)
        rl.release_render_target2d(target)
        raise
    return target, gains
