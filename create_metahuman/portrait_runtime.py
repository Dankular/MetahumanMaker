"""Read-only portrait validation. Importable in an offline Python worker without bpy.

evaluate({'dna': digest, 'body': {...}, ...}) accepts only observations for
the supplied rig. Each optional section is independent. A missing section
is pending. Numeric work runs locally and no input images or file paths are
copied into the report. Camera coordinates are cm, original-image pixels.
"""
import csv
from hashlib import sha256
from pathlib import Path
import math
import re


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _identity(dna):
    _check(isinstance(dna, str) and re.fullmatch('[a-f0-9]{64}', dna), 'Expected a DNA SHA-256')


def _number(value):
    result = float(value)
    _check(math.isfinite(result), 'Nonfinite measurement')
    return result


def _positive(value):
    result = _number(value)
    _check(result > 0, 'Expected a positive measurement')
    return result


def _scale(evidence):
    """Minimum supported bilateral correction, with compensation on child joints."""
    import numpy as np
    valid = [item for item in evidence if item.get('eligible')]
    if len(valid) < 2:
        return 1., 'insufficient bilateral observations'
    rays = np.asarray([row['view_ray'] for row in valid], dtype=float)
    _check(rays.shape == (len(valid), 3) and np.allclose(np.linalg.norm(rays, axis=1), 1.),
           'Invalid camera directions')
    if (rays @ rays.T).min() >= math.cos(math.radians(12.)):
        return 1., 'directions too similar'
    errors = np.array([_positive(e['ratio']) - 1. for e in valid])
    sign = np.sign(errors[0])
    if (sign * errors).min() < .025:
        return 1., 'inconsistent displacement'
    for e in valid:
        side = np.array([_number(x) for x in e['side_px']])
        if len(side) != 2 or (sign * side).min() < .01 * _positive(e['projected_px']):
            return 1., 'asymmetric displacement'
    shift = min(.04, .65 * (np.abs(errors).min() - .025))
    if shift < .005:
        return 1., 'below resolution'
    return round(float(1. + sign * shift), 5), 'supported'


def _project(rows, camera):
    import numpy as np
    basis = np.array([camera[k] for k in ('right', 'down', 'ahead')], dtype=float)
    _check(basis.shape == (3, 3) and np.allclose(basis @ basis.T, np.eye(3), atol=1e-5),
           'Camera axes must be orthonormal')
    wh = np.array([_positive(v) for v in camera['wh']])
    focal = _positive(camera['f'])
    _check(wh.shape == (2,) and math.isclose(1024 * focal / max(wh), _positive(camera['focal']), rel_tol=1e-5),
           'Mismatched sensor crop')
    xyz = (np.array(rows, dtype=float) - np.array(camera['at'])) @ basis.T
    _check(np.isfinite(xyz).all() and (xyz[:, 2] > 0).all(), 'Missing or behind-camera body point')
    return wh / 2 + focal * xyz[:, :2] / xyz[:, 2:]


def _body(dna, data):
    """Separate the effect of posture from the effect of moving the camera."""
    import numpy as np
    fit, art, native, prop = [data[k] for k in ('fit', 'articulation', 'observed', 'proportions')]
    _check(all(doc['dna'] == dna for doc in (fit, art, native, prop)), 'Different body DNA')
    _check(art['sizes'] == prop['sizes'], 'Changed scale underneath pose')
    _check(art.get('baseline') == prop.get('baseline') == native.get('fit'), 'Different pose baseline')
    _check(art.get('proportions') == native.get('proportions'), 'Different proportions')
    seen, report, evidence = set(), [], {'hip': [], 'shoulder': []}
    for i, (base, pose, shot, measure) in enumerate(zip(
            fit['shots'], art['views'], native['shots'], prop['views'], strict=True)):
        source = base['source']
        _check(source and source not in seen and source == pose['source'] == shot['source'] == measure['source'],
               'Repeated or mismatched body source')
        seen.add(source)
        _check(base['body'] == pose['body'] == shot['body'], 'Mismatched body visibility')
        if not base['body']:
            continue
        camera = pose['view']
        _check(shot['view'] == camera, 'Capture camera differs from fitted pose')
        joint_ids = sorted(k for k in base['target'] if k in base['joints'] and k in pose['joints'])
        _check(joint_ids, 'No measured joints')
        screen = np.array([base['target'][k] for k in joint_ids], dtype=float)
        _check(np.isfinite(screen).all() and screen.shape == (len(joint_ids), 2), 'Invalid joint target')
        def errors(joints, view):
            pixels = _project([joints[k] for k in joint_ids], view)
            return dict(zip(joint_ids, np.linalg.norm(screen - pixels, axis=1).tolist()))
        old = errors(base['joints'], base['view'])
        camera_only = errors(base['joints'], camera)
        posed = errors(pose['joints'], camera)
        result = shot.get('articulated') or {}
        native_errors = result.get('errors_px', {})
        mismatches = [k for k in joint_ids if k not in native_errors or
                      abs(_number(native_errors[k]) - posed[k]) > .1]
        holds = list(pose.get('holds', ()))
        if not result.get('accepted') or not result.get('applied'):
            holds.append('pose not confirmed by native playback')
        if not result.get('clothing'):
            holds.append('no apparel component')
        if mismatches:
            holds.append('native landmark residuals differ from projected pose')
        if result.get('regressions'):
            holds.append('native joint regressions')
        for key in evidence:
            evidence[key].append(measure.get('evidence', {}).get(key, {}))
        report.append(dict(index=i, baseline_px=old, camera_only_px=camera_only, posed_px=posed,
                           native_disagreement=mismatches, apparel_components=len(result.get('clothing', [])),
                           holds=holds, missing=pose.get('missing', []),
                           unsupported_lower_limb=pose.get('unobserved_lower_limb', [])))
    recommendations, scales = {}, {}
    for key, rows in evidence.items():
        factor, reason = _scale(rows)
        chosen = _positive(prop['profile'].get(key, 1.))
        _check(chosen in (1., factor), 'Unsupported native scale for ' + key)
        recommendations[key] = dict(factor=factor, applied=chosen, reason=reason)
        if chosen == 1.:
            continue
        if key == 'hip':
            scales['pelvis'] = [1., 1., chosen]
            for joint in ('spine_01', 'thigh_l', 'thigh_r'):
                scales[joint] = [1., 1., 1. / chosen]
        else:
            for side in ('_l', '_r'):
                scales['clavicle' + side] = [chosen] * 3
                scales['upperarm' + side] = [1. / chosen] * 3
    _check(scales == prop['sizes'], 'Missing reciprocal child scales or unexpected joint scaling')
    return dict(views=report, bilateral=recommendations, scale_tracks=scales,
                garment_clearance_verified=False, depth_measured=False)


def _transfer(dna, data):
    """Verify a clean workspace without reading references from a previous fit."""
    root = Path(data['workspace']).resolve(strict=True)
    prior = data['source_dna']
    _identity(prior)
    _check(prior != dna and root.is_dir(), 'Use a distinct workspace and character')
    files = set()
    for stage, record in data['steps'].items():
        _check(record['dna'] == dna and record['files'], 'Stale or empty stage ' + stage)
        for name, digest in record['files'].items():
            rel = Path(name)
            _check(not rel.is_absolute() and '..' not in rel.parts, 'Nonlocal build artifact')
            p = (root / rel).resolve(strict=True)
            _check(p.is_relative_to(root) and p.is_file() and p.stat().st_nlink == 1,
                   'Artifact outside workspace or shared with another build')
            current = sha256()
            with p.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    current.update(block)
            _check(current.hexdigest() == digest, 'Changed build artifact in ' + stage)
            files.add(p)
    missing = sorted({'fit', 'rig', 'render', 'review'} - data['steps'].keys())
    pending = {}
    regions = ('nose', 'jaw', 'hair', 'brows', 'makeup', 'lips')
    for index, row in enumerate(data['views']):
        rejected = []
        for name in regions:
            test = row.get('regions', {}).get(name)
            if (not test or not test.get('visible') or not test.get('reviewed') or
                    _number(test['after']) > _number(test['before'])):
                rejected.append(name)
        if not row.get('trusted', False):
            rejected.extend(k for k in ('nose', 'jaw') if k not in rejected)
        pending[str(index)] = rejected
    return dict(verified_files=len(files), missing_steps=missing, pending_regions=pending,
                complete_evidence=bool(len(pending) >= 2 and not missing and not any(pending.values())))


def read_trace(file, columns):
    """Read a CSV profiler export using explicit semantic-to-capture column names.

    No conversion between bytes and MB or CPU and GPU columns is inferred.
    """
    with open(file, encoding='utf-8-sig', newline='') as stream:
        table = csv.DictReader(stream)
        _check(table.fieldnames and set(columns.values()) <= set(table.fieldnames),
               'Missing requested profiler channel')
        rows = [{key: _number(row[col]) for key, col in columns.items()} for row in table]
    _check(len(rows) >= 2, 'Need at least two measured frames')
    return rows


def _stats(values):
    import numpy as np
    series = np.array([_number(v) for v in values])
    _check(len(series) and np.all(series >= 0), 'Negative or empty trace')
    return dict(count=len(series), mean=float(series.mean()), p95=float(np.percentile(series, 95)),
                maximum=float(series.max()), peak_index=int(series.argmax()))


def _performance(data):
    rows = data['frames']
    _check(len(rows) >= 2 and all(r['frame'] == rows[0]['frame'] + i for i, r in enumerate(rows)),
           'Non-contiguous timing trace')
    changes = [r['frame'] for last, r in zip(rows, rows[1:])
               if 'lod' in last and 'lod' in r and r['lod'] != last['lod']]
    channels = ('gpu_ms', 'frame_ms', 'solver_ms', 'resident_bytes', 'lod_jump_mm', 'seam_px')
    return dict(metrics={k: _stats(r[k] for r in rows) for k in channels if all(k in r for r in rows)},
                missing=[k for k in channels if not all(k in r for r in rows)], transitions=changes,
                missed_budget=[r['frame'] for r in rows if 'frame_ms' in r and
                               _number(r['frame_ms']) > _positive(data['budget_ms'])])


def _textures(data):
    """Paired frame traces include true misses, even on a camera cut."""
    import numpy as np
    rows = []
    resident, virtual = data['resident'], data['virtual']
    for old, new in zip(resident, virtual, strict=True):
        for key in ('frame', 'camera', 'lighting', 'pose', 'texels_per_mm', 'cut', 'map_sha256'):
            _check(old[key] == new[key], 'Changed texture comparator ' + key)
        _check(_positive(old['texels_per_mm']) and old['fully_resident'], 'Unverified resident control')
        a, b = [np.asarray(row['rgb'], dtype=float) for row in (old, new)]
        mask = np.asarray(old['seam_mask'], dtype=bool)
        _check(a.ndim == 3 and a.shape[2] == 3 and a.shape == b.shape and a.shape[:2] == mask.shape
               and np.isfinite(a).all() and np.isfinite(b).all() and mask.any() and (~mask).any(),
               'Missing matched face and UV seam samples')
        delta = np.sqrt(np.mean((a - b) ** 2, axis=2))
        misses = _number(new['page_misses'])
        _check(misses >= 0 and misses.is_integer(), 'Page misses must be measured counts')
        rows.append(dict(frame=old['frame'], cut=bool(old['cut']), mip_delta=_number(new['mip']) - _number(old['mip']),
                         misses=int(misses), seam_error=_stats(delta[mask]), interior_error=_stats(delta[~mask])))
    return dict(pairs=rows, cut_observed=any(v['cut'] for v in rows),
                camera_motion=any(a['camera'] != b['camera'] and not b['cut'] for a, b in zip(resident, resident[1:])),
                traces={k: _performance(dict(frames=data[k], budget_ms=data['budget_ms']))
                        for k in ('resident', 'virtual')})


def evaluate(payload):
    """Run available validations only. Each observation carries its own DNA digest."""
    dna = payload['dna']
    _identity(dna)
    methods = {'body': lambda d: _body(dna, d), 'transfer': lambda d: _transfer(dna, d),
               'performance': _performance, 'textures': _textures}
    names = (*methods, 'decoder', 'vellus', 'surfaces')
    result = dict(dna=dna, pending=[k for k in names if k not in payload])
    for key in names:
        if key not in payload:
            continue
        data = payload[key]
        if key != 'body':
            _check(data['dna'] == dna, 'Mixed identity in ' + key)
        if key in methods:
            result[key] = methods[key](data)
        else:
            if __package__:
                from . import portrait_runtime_surfaces as surface
            else:
                import portrait_runtime_surfaces as surface
            result[key] = getattr(surface, key)(data)
    return result
