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
        for row in eye.get('views', []):
            index = str(row['index'])
            if row.get('status') != 'observed':
                missing.append(index + '/visibility')
                continue
            for metric in ('pupil','glint','tear'):
                detail = row.get(metric) or {}
                if detail.get('status') != 'resolved':
                    missing.append(index + '/' + metric)
                elif metric != 'tear' and not detail.get('subpixel', False):
                    missing.append(index + '/' + metric + '_precision')
            if row.get('gaze_error_widths') is None:
                missing.append(index + '/gaze')
        if not eye.get('views'):
            missing.append('observations')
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


# These are facial skin influences. Never unlock the spine, jaw or head track.
THROAT = {'FACIAL_L_12IPV_' + k for k in ('UnderChin1', 'UnderChin2', 'UnderChin3',
                                         'UnderChin4', 'Jawline2')}
SUPPORT = {'FACIAL_L_12IPV_NeckA1', 'FACIAL_C_12IPV_AdamsA1'}


def profile_trial(fit, view, offsets):
    """Return absolute camera-specific offsets for an isolated, reversible native test."""
    row = fit['correctives']['side_projections']['profile']
    trial = row['trial']['additional_skin_support']
    camera = hashlib.sha256(json.dumps(view, sort_keys=True, allow_nan=False).encode()).hexdigest()
    _require(view['role'] == 'profile' and row['camera'] == camera, 'Different profile camera')
    _require(trial.get('absolute') is True and trial['neutral']['passed'] is True and
             trial['mesh']['tested'] and trial['mesh']['min_normal_cosine'] > 0 and
             trial['collar_motion_mm'] == 0 and set(trial['added_controls']) == SUPPORT,
             'Incomplete profile protection')
    gain = trial['retraced_gain_px']
    _require(len(gain) >= 3 and all(math.isfinite(x) and x > 0 for x in gain), 'Throat station regressed')
    replacement = trial['replacement']
    _require(set(replacement) == THROAT | SUPPORT and THROAT <= set(offsets)
             and not SUPPORT.intersection(offsets), 'Incompatible throat weights')
    for key in replacement:
        delta = replacement[key]
        _require(len(delta) == 3 and math.hypot(*delta) <= .45 and
                 math.dist(delta, offsets.get(key, (0.,0.,0.))) <= .250001,
                 'Unsafe profile offset')
    _require(set(trial['frozen']) <= THROAT, 'Invalid locked collar influence')
    for key in trial['frozen']:
        _require(replacement[key] == offsets[key], 'Moved locked collar influence')
    return {**offsets, **replacement}


def cheek_trial(fit, row, index, side):
    """Apply one measured cheek delta to its exact recorded pose, never cumulatively."""
    _require(row['dna'] == fit['dna'] and side in ('L','R'), 'Different native head or cheek')
    role = row['view']['role']
    view = fit['correctives']['registered'][f'{role}_{index}']
    candidate = view['optical']['cheek_trial'][side]
    digest = hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()
    _require(candidate.get('status') == 'trial_only' and candidate['units'] == 'cm delta' and
             candidate['staged_row'] == digest and candidate['tag'] == 'cheek.' + side and
             candidate['mesh']['tested'] and candidate['check']['improved'] and not candidate['check']['blocked'],
             'Cheek proposal unavailable on this camera or pose')
    offsets = row['joint_offsets'].copy()
    _require(bool(candidate['joint_offsets']), 'No fitted cheek influence')
    for key, delta in candidate['joint_offsets'].items():
        _require(re.fullmatch('FACIAL_' + side + '_12IPV_(?:CheekL|Jawline)[0-9]{1,2}', key)
                 and len(delta) == 3 and math.hypot(*delta) <= .116, 'Invalid cheek influence')
        value = [a+b for a,b in zip(offsets.get(key, (0.,0.,0.)), delta, strict=True)]
        _require(math.hypot(*value) <= .55, 'Cheek exceeds the pose bounds')
        offsets[key] = value
    return offsets
