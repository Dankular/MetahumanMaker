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
    approved = fit.get('view_choices',{})
    role = capture.get('view_role')
    applied = []
    if approved.get('motion'):
        profile=approved['motion']
        _require(profile==capture.get('motion') and profile['version']==active['version']
                 and profile['dna']==capture['dna'] and profile['gains']==
                 fit['evidence']['motion_response']['calibrated'], 'Missing calibrated strain response')
        applied.append('motion')
    group = fit.get('assembly_choices',{}).get('appearance',{}).get(role)
    layers = capture.get('appearance_layers')
    if group:
        _require(layers and layers['signature']==_stamp(group) and group['role']==layers['role']==role
                 and layers['assembly']==group['assembly']==_stamp(capture['assembly'])
                 and layers['camera']==group['camera'] and group['dna']==capture['dna']
                 and group['version']==active['version'], 'Different registered appearance')
        if group.get('temple'):
            donor = group['temple']
            desc = layers['temple']
            _require(desc=={k:donor[k] for k in ('label','mode','donor','roots','approval')}
                     and donor['donor'] not in capture['grooms'], 'Duplicate or changed temple lock')
            if desc['mode']=='fitted':
                binding = capture['grooms'][desc['label']]
                _require(binding['transferred'] and binding['visible'] and binding['curves']==desc['roots'],
                         'Incomplete temple readback')
            else:
                _require(desc['mode']=='hidden' and desc['label'] not in capture['grooms'], 'Wrong hair style')
            applied.append('temple')
        if group.get('tail'):
            tail = group['tail']
            binding = capture['grooms'][tail['label']]
            _require(binding['transferred'] and binding['visible'] and binding['curves']==tail['trial_state']['curves']
                     and layers['tail']['token']==tail['token']
                     and layers['tail']['archive']==tail['trial_state']['archive'], 'Different tail accessory')
            applied.append('tail')
        if group.get('colour'):
            tint = group['colour']
            proof = layers['colour']
            _require(approved.get('iris') and proof['approval']==tint['approval']
                     and tint['approval']==_stamp({k:v for k,v in tint.items() if k!='approval'})
                     and tint==fit['evidence']['primary_colour']
                     and tint['controls']==proof['controls'] and role=='primary'
                     and tint['assembly']==layers['assembly'] and tint['camera']==layers['camera']
                     and tint['pose']==capture['pose_input'], 'Unverified primary eye calibration')
            for side in 'LR':
                desired = dict(proof['original'][side], **tint['controls'][side])
                actual = capture['eye_settings']['eyes'][side]['material']
                _require(tint['checks'][side]['eligible'] and actual==proof['values'][side]
                         and desired.keys()==actual.keys()
                         and all(math.isclose(desired[k],actual[k],abs_tol=.000001) for k in desired),
                         'Different colour or sibling control on '+side)
            applied.append('primary_colour')
    else:
        _require(not layers, 'Unreviewed appearance layers')
    if approved.get('iris'):
        rule = approved['iris']
        key = rule['variable']
        starting = (layers['colour']['original'] if group and group.get('colour') else
                    {s:capture['eye_settings']['eyes'][s]['material'] for s in 'LR'})
        _require(rule['version']==active['version'] and rule['dna']==capture['dna']
                 and all(math.isclose(starting[s][key],
                                      rule['value'],abs_tol=.00001) for s in 'LR'),
                 'Missing approved optical adjustment')
        applied.append('iris')
    if approved.get('primary'):
        choice = approved['primary']
        pose = choice['combined']
        eyes = approved.get('eyes')
        if eyes:
            _require(eyes['source']==pose and eyes['dna']==capture['dna'] and eyes['version']==active['version']
                     and eyes['proof']==fit['evidence']['eye_alignment']['sha256']
                     and eyes['proofs']=={k:fit['evidence'][k]['sha256'] for k in ('film','film_support')},
                     'Eye review belongs to another fit')
            verify_eyes(eyes,capture['makeup'],capture['eye_settings'])
            applied.append('eyes')
            pose=eyes['pose']
        _require(role=='primary' and _digest(pose)==_digest(capture['pose_input']),
                 'Wrong pose or missing approved correction')
        applied.append(choice['name'])
    if approved.get('brow'):
        action=approved['brow']
        proof=capture['grooms'].get(action['label'],{})
        _require(proof.get('visible') and proof.get('transferred') and proof['curves']==action['curves'],
                 'Missing approved eyebrow accessory')
        applied.append('brow')
    assembly = capture.get('assembly')
    if assembly:
        measured=fit['evidence']['body_sweep']
        _require(assembly['measured']==_stamp(measured)
                 and all(assembly[k]==measured[k] for k in ('parent','dna','full_dna','version','layout',
                                                            'plan','face','body','skeleton'))
                 and assembly['version']==active['version'] and measured['dna']==fit['dna']
                 and measured['parent']==fit['parent'] and assembly['matched']==measured['checked']['matched']==92
                 and assembly['max_weld_mm']==measured['checked']['max_weld_mm']<=.005
                 and assembly['layout']==material['inputs']['layout'] and assembly['full_dna']!=fit['dna']
                 and not assembly.get('pose_scales') and not measured.get('anatomy_transfer',True),
                 'Unverified native body or doubled width compensation')
        applied.append('body')
    return dict(frame=capture['sha256'], mounted=sorted(active['installed']), reviewed=applied, assembly=assembly,
                **({'appearance':layers} if layers else {}),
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


def _stamp(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def guarded_view(fit, row, index, *, evidence=None):
    """Apply one measured, reversible view correction to its original pose.

    The host supplies only inspected variants. Refuse a different DNA, photo,
    pose, material revision or repeated application. Leave neutral DNA alone.
    """
    reports = fit.get('evidence',{}) if evidence is None else evidence
    original = _stamp(row)
    role = row['view']['role']
    evidence_name = {'primary':'cheek','profile':'constrained'}.get(role)
    if evidence_name not in reports:
        return row, None
    report = reports[evidence_name]
    _require(row['dna']==fit['dna']==report['dna'] and not report['applied'] and
             report['version']==fit['materials']['version'] and len(report['frames'])==4,
             'Mismatched native trial')
    tests = report['tests']
    if not tests or any(s['status'] in ('regressed','unobserved','incomplete') for s in tests.values()):
        return row, None
    if role=='primary':
        if not (report['passed'] and report['locked'] and report['runs'] and not report['blocked']
                and not report['guards']['blocked'] and report['contour_passed']):
            return row, None
        _require(original==report['staged_row'] and
                 fit['correctives']['registered'][f'{role}_{index}']['optical']['agreement']==report['agreement'],
                 'Different cheek registration')
        offsets = cheek_trial(fit,row,index,report['side'])
        return dict(row,joint_offsets=offsets), evidence_name
    binding = report['binding']
    _require(report['variable']=='camera' and report['locked_except_camera'] and
             binding['row']==original and binding['original']==row['view'] and
             binding['fields']==report['version'] and binding['parent']==fit['parent'] and
             binding['mesh']==fit['geometry']['actual_mesh'] and binding['dna']==fit['dna'] and
             _stamp(binding)==report['token'],'Profile evidence is bound to another pose')
    if not report['registration']['registration_supported']:
        return row, None
    held = set(report['held_out'])
    required = ('chin','throat','lip','fold','tip')
    if len([k for k in held if k.startswith('neck/')])<3:
        return row, None
    for name in required:
        rows = [v for k,v in tests.items() if k.startswith(name+'/') and k in held]
        if not rows or any(v['status']!='improved' for v in rows):
            return row, None
    return dict(row,view=binding['candidate']), evidence_name


def lid_geometry(baseline, candidate, template, control, tracking):
    """Confirm six optical-flow measurements against the same physical eyelid vertices.

    Inputs are the two projected, skinned head meshes in capture pixels.
    Template vertex IDs may be unordered. Match each tracked point once on
    the control frame and carry that vertex into the trial. A new detector
    fit cannot change the correspondence.
    """
    import numpy as np
    a,b = np.asarray(baseline,float),np.asarray(candidate,float)
    _require(a.shape==b.shape and a.ndim==2 and a.shape[1]==2 and
             np.isfinite(a).all() and np.isfinite(b).all(),'Invalid skinned lid projection')
    result = {}
    for side in 'LR':
        tracked = tracking[side]
        reasons = []
        checks = {}
        result[side] = dict(status='held',reasons=reasons,stations=checks,
                            redetection_conflicts=tracked.get('disagreement',[]))
        if tracked['status'] not in ('tracking_only','measured'):
            reasons.append('unconfirmed edge tracking')
            continue
        eye = control[side]
        axis = np.asarray(eye['down'],float)
        width = eye['width_px']
        _require(axis.shape==(2,) and abs(np.linalg.norm(axis)-1)<1e-5 and width>0,
                 'Invalid lid chord or roll')
        for margin,tag in (('upper','top'),('lower','low')):
            item = template['crv_eyelid_'+margin+'_'+side.lower()]
            ids = np.asarray(item['vIDs'])
            _require(item.get('mesh','head_lod0_mesh')=='head_lod0_mesh' and item.get('type','curve')=='curve'
                     and ids.ndim==1 and len(ids)>=3 and
                     ids.dtype.kind in 'iu' and ids.min()>=0 and ids.max()<len(a),'Invalid lid template')
            matched=set()
            for pos,point in (('left','left'),('center','mid'),('right','right')):
                p = np.asarray(eye['tracking'][tag+'_'+point],float)
                _require(p.shape==(2,) and np.isfinite(p).all(),'Invalid native eye station')
                distances = np.linalg.norm(a[ids]-p,axis=1)
                i = int(distances.argmin())
                vertex = int(ids[i])
                if vertex in matched or distances[i]>.06*width:
                    reasons.append('unregistered '+margin+' '+pos)
                matched.add(vertex)
                d = b[vertex]-a[vertex]
                rec = checks.setdefault(pos,{})
                rec[margin] = dict(vertex=vertex,distance_px=float(distances[i]),
                                   along_px=float(d@axis),movement_px=float(np.linalg.norm(d)))
        for pos,rec in checks.items():
            track = tracked['stations'][pos]
            delta = rec['lower']['along_px']-rec['upper']['along_px']
            difference = max(abs(value-delta) for value in track['gap_px'])
            gain = min(abs(value)-abs(value-delta) for value in track['target_px'])
            rec.update(delta_px=delta,tracking_error_px=difference,minimum_gain_px=gain)
            if (rec['upper']['movement_px']>max(.5,.0025*width)
                    or difference>max(1.,.005*width)
                    or gain<=track['threshold_px'] or
                    not all(value*delta>0 for value in track['gap_px'])):
                reasons.append('motion conflict '+pos)
        if not reasons:
            result[side]['status']='geometry_and_tracking'
    return result


def iris_colour(fit, series):
    """Select a shared saturation only when independent restored trials agree.

    Never estimate colour from the brow or the sclera. A weak view may veto
    a change on either eye. A primary win and a separate supporting win are
    both required. Do not mix in simultaneous roughness or value changes.
    """
    _require(series['dna']==fit['dna'] and series['version']==fit['materials']['version']
             and series['applied'] is False,'Different fitted eye stack')
    variable = 'Iris Global Saturation'
    solutions = {}
    seen = set()
    for view in series['views'].values():
        index = view['index']
        _require(index not in seen,'Duplicate optical view')
        seen.add(index)
        choices = {}
        for group in view['series'].values():
            if len(group['frames'])<6:
                continue
            for sample in group['tests'].values():
                if sample['variable']!=variable:
                    continue
                key = (sample['original'],sample['value'])
                _require(all(math.isfinite(x) and .45<=x<=1.85 for x in key) and key[0]!=key[1],
                         'Invalid tested iris saturation')
                sides = sample['eyes']
                if set(sides)!={'L','R'} or any('iris.saturation' not in s for s in sides.values()):
                    continue
                wins = [s for s in 'LR' if sides[s]['iris.saturation']['status']=='closer']
                if wins and all(t['status'] in ('hold','closer') for s in sides.values() for t in s.values()):
                    choices[key] = wins
        for key,wins in choices.items():
            solutions.setdefault(key,{})[index] = wins
    eligible = [(key,wins) for key,wins in solutions.items()
                if 0 in seen and len(seen)>=2 and set(wins)==seen]
    if len(eligible)!=1:
        return None
    (base,value),wins = eligible[0]
    return dict(variable=variable,original=base,value=value,
                resolved={str(i):s for i,s in wins.items()})


def reviewed_pose(original, choices, version, *, trial=None, allow_shape=True):
    """Replay approved pose and optical controls on a fresh instance of one row.

    A neck trial may bring its own offsets. It must keep the original
    snapshot, camera, expression and lighting until the reviewed camera is
    selected here. The same choice cannot be accumulated twice.
    """
    role = original['view']['role']
    selected = choices.get(role)
    optics = choices.get('iris')
    current = original if trial is None else trial
    layers = []
    _require(trial is None or (role=='profile' and
             dict(trial,joint_offsets=original['joint_offsets'])==original),
             'Unrelated pose trial')
    if selected and allow_shape:
        _require(selected['dna']==original['dna'] and selected['version']==version and
                 selected['original']==_stamp(original) and selected['field']==
                 {'primary':'joint_offsets','profile':'view','support':'raw'}.get(role),
                 'Maker review belongs to another staged row')
        change = {selected['field']:selected['value']}
        _require(_stamp(dict(original,**change))==selected['pose'],'Changed reviewed pose')
        current = dict(current,**change)
        layers.append(selected['name'])
    throat = choices.get('throat')
    if role=='profile' and throat and trial is None and allow_shape:
        _require(selected and selected['name']=='constrained' and
                 throat['original']==_stamp(original) and throat['version']==version and
                 throat['dna']==original['dna'] and throat['camera']==_stamp(current['view']),
                 'Missing protected camera for neck controls')
        current = dict(current,joint_offsets=throat['offsets'])
        _require(_stamp(current)==throat['pose'],'Different profile controls')
        layers.append('throat')
    if optics:
        key = optics['variable']
        params = current['trial'].get('eye_optics',{})
        _require(optics['dna']==original['dna'] and optics['version']==version and
                 key=='Iris Global Saturation' and .45<=optics['value']<=1.85 and
                 key in params and abs(params[key]-optics['original'])<.00001,
                 'Different reviewed eye material')
        current = dict(current,trial=dict(current['trial'],eye_optics={**params,key:optics['value']}))
        layers.append('iris')
    return current,layers


def groom_choice(fit, *, inspected):
    """Select an independently checked infill only on its inspected primary pose.

    Preserve a noisy brightness-peak warning even if the tracked skin is
    stable. It cannot be waived automatically or for any other station.
    """
    if inspected is not True:
        return None
    tests = fit['evidence']
    original, actual = tests['brow'], tests['combined_brow']
    side = actual['side']
    for proof in (original,actual):
        _require(proof['dna']==fit['dna'] and proof['version']==fit['materials']['version'] and
                 proof['token']==actual['token'] and proof['side']==side and side in ('L','R') and
                 proof['restored'] and len(proof['frames'])==4 and not proof['guards']['blocked'],
                 'Unrelated or unprotected brow trial')
        before,after = proof['readback']
        _require(not before['visible'] and after['visible'] and before['material']==after['material']
                 and before['archive']==after['archive'] and after['transferred'] and after['curves']>0
                 and after['token']==proof['token'],'Unverified brow source or binding')
        for frame in ('control','repeat'):
            for tag in ('outer','crest'):
                row = proof['stations'][frame][side+'_'+tag]
                if not row['observed'] or row['minimum_gain']<=max(.2,2*row['noise']):
                    return None
    if not original['passed_numeric'] or original['held'] or after.get('context')!='reviewed_cheek_and_iris':
        return None
    if actual['held']:
        check = actual.get('independent_inner',{})
        expected = {anchor+' protected optical shift '+side+'_inner' for anchor in ('control','repeat')}
        if (set(actual['held'])-expected or not check.get('verified') or check['stations']<17
                or check['anchor_pairs']<4 or check['patch_tracks']<8 or check['min_correlation']<.99
                or any(not 0<=check[k]<=.2 for k in ('maximum_px','max_patch_px','max_landmark_px'))):
            return None
    elif not actual['passed_numeric']:
        return None
    return dict(token=_digest(actual['token']),label=after['label'],curves=after['curves'],
                archive=_digest(after['archive']),side=side,retained_warnings=list(actual['held']))


def neck_choice(fit, original):
    """Keep local support separate from the camera calibration and the shared shape."""
    proof = fit['evidence']['registered_throat']
    _require(proof['locked'] and not proof['applied'] and len(proof['frames'])==4
             and proof['dna']==fit['dna']==original['dna'] and proof['version']==fit['materials']['version'],
             'Incompatible throat trial')
    tests=proof['tests']
    regions={name.split('/')[0] for name in tests}
    if not {'chin','throat','neck','fold','lip','tip'}<=regions:
        return None
    for name,value in tests.items():
        if name.startswith('throat/'):
            if value['status']!='improved':
                return None
        elif value['status'] not in ('protected','improved'):
            return None
    return profile_trial(fit,original['view'],original['joint_offsets'])

def eye_choice(fit, row, review, capture):
    """Combine only independently inspected liner, aim and opening controls.

    Hold the other eye and all skin and pigment channels fixed. Neither an
    unmeasured margin nor a pooled improvement can override a worse result.
    """
    if not review.get('keep') or row['view']['role']!='primary':
        return None
    evidence = fit['evidence']
    alignment = evidence['eye_alignment']
    proofs = {k:evidence[k]['sha256'] for k in ('film','film_support')}
    key = review['test']
    if (alignment['sha256']!=review.get('report') or any(review.get(k)!=v for k,v in proofs.items())
            or alignment['camera']!=_stamp(row['view']) or key not in alignment['checks']):
        return None
    test = alignment['checks'][key]
    if any(not test[s]['closer'] or test[s]['further'] for s in 'LR'):
        return None
    for name in ('film','film_support','eye_alignment'):
        _require(evidence[name]['dna']==fit['dna'] and evidence[name]['version']==fit['materials']['version'],
                 'Eye tests from another identity')
    values = test['inputs']
    _require(set(values)=={'raw','liner'} and .1<=values['liner']<=1.,'Unapproved cosmetic trial')
    controls = values['raw']
    _require(controls and all(re.fullmatch('eye(Look(Left|Right|Up|Down)|UpperLidUp)[LR]',k)
             and 0.<=v<=1. and abs(v-row['raw'][k])<=(.051 if k.startswith('eyeLook') else .18)
             for k,v in controls.items()),'Excessive or unrelated gaze adjustment')
    changed = dict(row,raw={**row['raw'],**controls})
    base = {k:v for k,v in changed.items() if k not in ('view','joint_offsets')}
    _require(capture['dna']==row['dna']==fit['dna'] and capture['label']=='e0_'+key+'_0'
             and capture['base']==_stamp(base) and capture['camera']==row['view']
             and capture['offsets']==row['joint_offsets']
             and all(capture['eye_pose'][k]==v for k,v in controls.items()),'Unmatched eye pose')
    lamp = capture['optical']['lights']['Portrait eye reflection']
    actual = {'eye specular':lamp['specular'],'eye radius':lamp['radius']}
    for side in 'LR':
        _require(actual==evidence['film']['checks'][side]['softspot']['optical']
                 and actual==evidence['film_support']['checks'][side]['softspot']['settings'],
                 'Catchlight not verified in both views')
    return dict(dna=fit['dna'],version=alignment['version'],source=_stamp(row),pose=_stamp(changed),
                proof=alignment['sha256'],proofs=proofs,controls=controls,light=actual,
                makeup=capture['makeup'],liner=round(values['liner'],4),
                unresolved={s:test[s]['unresolved'] for s in 'LR'})


def reviewed_eyes(row, decision, version):
    """Apply once, after the baseline groom has been bound to the approved pose."""
    _require(row['view']['role']=='primary' and row['dna']==decision['dna'] and version==decision['version']
             and _stamp(row)==decision['source'],'Different primary eye registration')
    pose = dict(row,raw={**row['raw'],**decision['controls']})
    _require(_stamp(pose)==decision['pose'],'Eye control changed')
    return pose


def verify_eyes(decision, makeup, optics):
    lamp = optics['lights']['Portrait eye reflection']
    _require(makeup==decision['makeup'] and all(math.isclose(lamp[k],decision['light']['eye '+k],
             abs_tol=1.e-6) for k in ('specular','radius')),'Missing reviewed liner or catchlight')
