"""One checked portrait stage shared by local hosts. No bpy or Unreal import.

The material baker and the native readback belong to the candidate DNA. Body
and simulation samples belong to the unchanged parent rig. Keep them separate
even if the vertex positions happen to agree.
"""
import hashlib
import json
from pathlib import Path
import math
import re


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch('[a-f0-9]{64}', value):
        raise ValueError('Expected a SHA-256 digest')
    return value


def _read(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _digest(expected):
        raise ValueError('Changed portrait input ' + path.name)
    return json.loads(data)


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def verify_geometry(plan, check):
    parent, child = (_digest(plan[k]) for k in ('parent', 'sha256'))
    _require(plan.get('kind') == 'maker' and child != parent and check['parent'] == parent and
             check['sha256'] == child, 'Different fitted head or parent')
    for key in ('actual_mesh', 'source_mesh', 'layout_sha256'):
        _digest(check[key])
    for key, maximum in [('maximum_roundtrip_mm', .001), ('source_error_mm', .001),
                         ('collar_change_mm', .002)]:
        value = float(check[key])
        _require(math.isfinite(value) and 0 <= value <= maximum, 'Native geometry failed ' + key)
    _require(check['vertices'] == 24049 and check['lods'] == plan['lods'] and
             check['moved_over_0_01_mm'] > 0, 'Missing fitted LODs or native movement')
    return parent, child


def _materials(data, parent, child, check):
    root = Path(data['root']).resolve()
    _require(root.name == _digest(data['version']) and data['dna'] == child, 'Unrelated field version')
    record = _read(root / 'receipt.json', data['manifest'])
    source = record['inputs']
    _require(source['parent'] == parent and source['dna'] == child and source['layout'] == check['layout_sha256']
             and record['fields'] == data['fields'], 'Rebake fields on this native UV layout')
    _require({'lip_wet', 'lip_dry'} <= set(record['fields']), 'Missing separate lip zones')
    for field in [record['skin'], record['optics'], *record['fields'].values()]:
        path = (root / field['file']).resolve()
        _require(path.parent == root and path.name == field['file'] and
                 hashlib.sha256(path.read_bytes()).hexdigest() == _digest(field['sha256']),
                 'Missing or changed field on disk')
    return dict(version=data['version'], manifest=data['manifest'], inputs=source,
                skin=record['skin'], optics=record['optics'], fields=record['fields'])


def prepare(plan, check, *, maps, correctives, runtime):
    """Run each adapter once. A missing measurement stays explicit in its own report."""
    parent, child = verify_geometry(plan, check)
    materials = _materials(maps(), parent, child, check)
    fit = correctives()
    _require(fit['parent'] == parent and fit['sha256'] == child and fit['native_mesh'] == check['actual_mesh']
             and fit['applied'] is False, 'Correctives need a matching native readback and separate review')
    diagnostics = runtime()
    for key in ('anatomy', 'runtime'):
        _require(diagnostics[key]['dna'] == parent, 'Mixed source rig in ' + key)
    # Store every trace once. Consumers can inspect a single view, feature, or clip.
    report = dict(schema='maker-portrait-1', parent=parent, dna=child, geometry=check, materials=materials,
                  correctives=fit, runtime=diagnostics['runtime'], anatomy=diagnostics['anatomy'])
    pending = {key: sorted(set(report[key]['pending']) | set(report[key].get('held', {})))
               for key in ('runtime', 'anatomy')}
    pending['features'] = dict(fit['fit']['held'])
    pending['optics'] = {}
    for side in 'LR':
        eye = materials['optics']['eyes'].get(side, {})
        missing = []
        if eye.get('donor') is None or 'iris_normal.' + side not in materials['fields']:
            missing.append('iris')
        for metric in ('pupil_px', 'gaze_in_widths', 'glint_px'):
            if not any(row.get(metric) is not None for row in eye.get('views', [])):
                missing.append(metric)
        if missing:
            pending['optics'][side] = missing
    report['pending'] = pending
    json.dumps(report, allow_nan=False)
    return report


def verify_capture(fit, capture):
    """Never allow a successful frame to imply an unobserved fit or simulation passed."""
    material = fit['materials']
    active = capture['fields']
    _require(capture['dna'] == fit['dna'] and capture['source'] == fit['parent']
             and active['version'] == material['version'] and active['source'] == material['manifest'],
             'The frame uses another fit or material version')
    required = {'lip_wet', 'lip_dry'}
    eyes = {'iris_normal.L', 'iris_normal.R'}
    if eyes <= set(material['fields']):
        required.update(eyes)
    _require(required <= set(active['installed']), 'Incomplete material readback')
    _digest(capture['sha256'])
    return dict(frame=capture['sha256'], mounted=sorted(active['installed']),
                prepared_only=sorted(set(material['fields']) - set(active['installed'])),
                makeup=sorted(capture['makeup']), grooms=capture['grooms'])
