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


def prepare(plan, check, *, maps, correctives, runtime, regressions=None, strain=None):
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
    if regressions:
        original = regressions()
        if original is not None:
            _require(_digest(original['dna']) and original['applied'] is False
                     and set(original['items']) == {'L22','L23','L24','L25'},
                     'Expected an independent first-character replay')
            report['regressions'] = original
    if strain:
        motion = strain()
        _require(motion['child']==child and motion['source'] in (parent,child)
                 and (motion['source']==child or motion['rendered_approval'] is False),
                 'Different skin deformation evidence')
        report['strain'] = motion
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
    for role in ('iris_normal','wet','vessel'):
        pair = {role+'.L',role+'.R'}
        if pair <= set(material['fields']):
            required.update(pair)
    if (material['fields'].get('bent') or {}).get('prior'):
        required.add('bent')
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



def lower_lid(raw, side, delta):
    """Move a signed pair of RigLogic controls, cancelling the antagonist first."""
    _require(side in ('L', 'R') and math.isfinite(delta), 'Invalid lower lid step')
    up, down = 'eyeLowerLidUp'+side, 'eyeLowerLidDown'+side
    _require(all(0 <= raw.get(k, 0.) <= 1 for k in (up, down)), 'Invalid eyelid pose')
    value = max(-1., min(1., raw.get(down, 0.) - raw.get(up, 0.) + delta))
    return {up:round(max(-value, 0.),6), down:round(max(value, 0.),6)}


def lid_proposal(measurements, *, pixels=2048):
    """Require three consistent, independently measured arc stations on each side.

    Distances use the canthal axis for roll correction. Scale by each observation's
    eye width. Only the mobile lower margin may change in this trial.
    """
    _require(512 <= pixels <= 8192, 'Expected a calibrated sensor grid')
    result = {}
    for side in ('L', 'R'):
        report = result[side] = dict(status='held', stations={}, reasons=[])
        samples = [measurements[k].get(side, {}) for k in ('reference','control','repeat')]
        if any(s.get('status')!='measured' or not s.get('arcs') or
               not 30. <= s.get('width_px',0.) <= pixels*.45 for s in samples):
            report['reasons'].append('missing visible eyelid margins')
            continue
        width = min(s['width_px'] for s in samples)
        changes = []
        for station in ('left','center','right'):
            rows = report['stations'][station] = {}
            for margin in ('top','low','gap'):
                locations = [s['arcs'][station][margin] for s in samples]
                _require(all(math.isfinite(v) and abs(v)<=1 for v in locations), 'Invalid lid observation')
                ref, first, repeat = locations
                noise = abs(first-repeat)
                # Account for the native landmark grid and the independent repeat.
                floor = max(.003, .75/width, 2.*noise)
                errors = [ref-first, ref-repeat]
                direction = 1 if min(errors)>floor else -1 if max(errors)<-floor else 0
                rows[margin] = dict(errors=errors, noise=noise, floor=floor, direction=direction)
            gap, low, top = rows['gap'], rows['low'], rows['top']
            if not gap['direction'] or gap['direction']!=low['direction']:
                report['reasons'].append('inconsistent lower margin at '+station)
            elif (top['direction'] and max(map(abs,top['errors'])) >= min(map(abs,low['errors']))):
                report['reasons'].append('upper margin dominates at '+station)
            else:
                changes.append(low['direction']*min(map(abs,low['errors']+gap['errors'])))
        if report['reasons']:
            continue
        if min(changes) < 0 < max(changes):
            report['reasons'].append('conflicting arc motion')
            continue
        # The smallest supported movement bounds the first calibration step.
        gap_px = min(map(abs,changes))*width
        step = min(.32, gap_px * 1024./pixels * .056)
        if step < .025:
            report['reasons'].append('below the response floor')
            continue
        report.update(status='trial_only', error_px=gap_px, step=round(math.copysign(step,changes[0]),6))
    return result


def lid_trial(fit, row, index, proof, scale=1.):
    """Recompute a proposal from the registered control pair at absolute, bounded gain."""
    _require(row['dna']==fit['dna']==proof['dna'] and proof['version']==fit['materials']['version'],
             'Different head or optical materials')
    _require(math.isfinite(scale) and 0 < scale <= 1.5, 'Invalid lower lid gain')
    pose = hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False).encode()).hexdigest()
    view = next((v for v in proof['views'].values() if v['index']==index), None)
    _require(view is not None, 'No measurements on this camera')
    frames = view['frames']
    _require(view['staged_row']==pose and view['index']==index and
             frames['reference']==fit['materials']['inputs']['photos'][index] and
             _digest(frames['control']) and _digest(frames['repeat']), 'Different eye camera or expression')
    proposal = lid_proposal(view['measurements'],pixels=proof['gate'])
    _require(proposal==view['lids'], 'Changed eye measurements')
    result = row['raw'].copy()
    for side, trial in proposal.items():
        if trial['status']=='trial_only':
            result.update(lower_lid(result, side, min(.42,max(-.42,trial['step']*scale))))
    _require(result!=row['raw'], 'No supported lower lid movement')
    return result


def lid_response(measurements, tracked, *, pixels=2048):
    """Distinguish movement on the original lid edge from a fresh detector fit.

    Each aperture is measured in widths of the original eye. Use both candidate
    exposures, protect the opposite margin, and report detector disagreement.
    Missing tracks and unstable glints prevent further adjustment.
    """
    proposal = lid_proposal(measurements,pixels=pixels)
    result = {}
    for side in ('L','R'):
        base = measurements['control'][side]
        view = tracked.get(side,{})
        test = proposal[side]
        row = result[side] = dict(status='held', stations={}, reasons=[], disagreement=[], applied=False)
        if test['status']!='trial_only':
            row['reasons'].extend(test['reasons'])
            continue
        if not view.get('one_stable_reflection'):
            row['reasons'].append('unstable catchlight')
        axis = base['down']
        _require(len(axis)==2 and abs(math.hypot(*axis)-1.)<.00001, 'Invalid eye roll')
        limits = []
        for pos, key in [('left','left'),('center','mid'),('right','right')]:
            report = row['stations'][pos] = {}
            def along(tag,margin):
                d = view.get(tag,{}).get('lid_motion_px',{}).get(margin+'_'+key)
                if d is None:
                    return None
                _require(len(d)==2 and math.hypot(*d)<=.12*base['width_px'], 'Lost lid track')
                return sum(a*b for a,b in zip(axis,d))
            samples = [(along(k,'top'),along(k,'low')) for k in ('repeat','candidate','again')]
            if any(None in pair for pair in samples):
                row['reasons'].append('unobserved '+pos)
                continue
            (u,v),(t,l),(x,y) = samples
            noise = max(abs(u),abs(v),abs(t-x),abs(l-y))
            floor = max(.5,noise*3.)
            targets = [err*base['width_px'] for err in test['stations'][pos]['gap']['errors']]
            motion = [l-t,y-x]
            gain = min(abs(goal)-abs(goal-change) for goal in targets for change in motion)
            margin = max(abs(t),abs(x))
            report.update(target_px=targets, lower_px=[l,y], upper_px=[t,x], gap_px=motion,
                          minimum_gain_px=gain, noise_px=noise, threshold_px=floor)
            if noise>.65 or margin>max(.5,3.*abs(u)) or gain<=floor:
                row['reasons'].append('unstable or regressed '+pos)
            else:
                limits.append(min(abs(q) for q in targets)/max(abs(q) for q in motion))
            direct = [measurements[k][side].get('arcs',{}).get(pos,{}).get('gap')
                      for k in ('candidate','again')]
            if any(value is None for value in direct):
                row['disagreement'].append(pos)
                continue
            detected = [(a-base['arcs'][pos]['gap'])*base['width_px'] for a in direct]
            report['redetected_gap_px'] = detected
            if any(a*b<=0 or abs(a-b)>max(1.,3.*noise) for a,b in zip(detected,motion)):
                row['disagreement'].append(pos)
        if not row['reasons']:
            row['status']='tracking_only' if row['disagreement'] else 'measured'
            row['additional_gain_bound']=min(1.5,min(limits))
            row['step']=test['step']
    return result


def neck_registration(registration, observations, neck, posed_camera, *, maximum_deg=2.):
    """Constrain roll about the fitted nose ray using two independent neck rows.

    The prior native trial measured each row twice. Protect its control error
    without optimizing over either the jaw or the three reserved neck rows.
    Rotate the camera axes in place. The centre of projection and field of
    view stay fixed. Only a new native capture can confirm the result.
    """
    import numpy as np
    from scipy.optimize import minimize_scalar
    from scipy.spatial.transform import Rotation

    camera = registration['camera']
    focal = float(camera['f'])
    centre = np.asarray(camera['centre'], float)
    keys = ('right','down','ahead')
    def axes(c):
        basis = np.stack([c[k] for k in keys])
        _require(np.allclose(basis@basis.T, np.eye(3), atol=1e-5) and
                 np.linalg.det(basis)<0 and c['f']==focal and c['focal']==camera['focal'],
                 'Different camera basis or field of view')
        return basis

    neutral, posed = axes(camera), axes(posed_camera)
    _require(registration['registration_supported'] and not registration['mirrored_input']
             and focal>0 and 0<maximum_deg<=3 and len(neck)==2 and centre.shape==(2,),
             'Expected an unmirrored, registered profile and two neck constraints')
    anchors = registration['anchors']
    targets = {k:np.asarray(observations[k][:2],float) for k in anchors}
    points = {k:targets[k]+row['error_px'] for k,row in anchors.items()}
    nose = np.r_[points['tip']-centre,focal]
    nose /= np.linalg.norm(nose)
    values = np.asarray([[s[k] for k in ('y','reference','control','repeat','candidate','again')]
                         for s in neck], float)
    y,ref,original,repeat,first,second = values.T
    _require(np.isfinite(values).all() and y[1]-y[0]>=2 and
             np.max(abs(first-second))<=1 and np.max(abs(original-repeat))<=1,
             'Unstable or overlapping registration samples')
    control_error = np.minimum(abs(original-ref),abs(repeat-ref))

    def turn(angle):
        return Rotation.from_rotvec(nose*np.radians(angle)).as_matrix()

    def move(points,Q):
        xy = np.asarray(points)-centre
        r = np.column_stack((xy,np.full(len(xy),focal))) @ Q.T
        _require(np.all(r[:,2]>0),'Neck or anchor left the camera')
        return centre + r[:,:2]*(focal/r[:,2:])

    def cost(angle):
        Q = turn(angle)
        errors = []
        for x in first,second:
            a,b = move(np.column_stack((x,y)),Q)
            # Intersect the rotated observed segment with the same scan lines.
            if b[1]-a[1]<=1:
                return float('inf')
            at_y = a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1])
            errors.extend(abs(at_y-ref)-control_error)
        return float(max(errors))

    solve = minimize_scalar(cost, bounds=(-maximum_deg,maximum_deg), method='bounded')
    _require(solve.success and abs(solve.x)<maximum_deg-.0001 and solve.fun<=.25
             and cost(0)>solve.fun+.25,'No bounded improvement of both neck constraints')
    Q = turn(solve.x)
    moved = move(list(points.values()),Q)
    checks = {}
    for (name,row),pt in zip(anchors.items(),moved):
        error = pt-targets[name]
        radial = float(np.linalg.norm(error))
        _require(radial<=2*float(row['sigma_px']),'Registration lost '+name)
        checks[name] = dict(row,error_px=error.tolist(),radial_px=radial)
    right,down,ahead = Q @ neutral
    yaw = math.atan2(ahead[0],-ahead[1])
    horizontal = np.array([math.cos(yaw),math.sin(yaw),0])
    angles = np.degrees([yaw,math.asin(ahead[2]),math.atan2(down@horizontal,right@horizontal)]).tolist()
    def change(view,basis):
        return dict(view,angles=angles,**dict(zip(keys,(Q@basis).tolist())))
    registration = dict(registration,anchors=checks,camera=change(camera,neutral),
                        neck_rows=y.tolist(),roll_delta_deg=float(solve.x),
                        worst_constraint_delta_px=solve.fun,contour_approved=False)
    return dict(registration=registration,candidate=change(posed_camera,posed))
