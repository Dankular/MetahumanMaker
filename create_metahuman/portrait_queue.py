"""A view of real fitting results. Keep fit, driver and reference identity separate."""
import hashlib
import json
from pathlib import Path
import re


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _value(obj, path):
    for part in path.split('/'):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _stamp(value):
    return _digest(json.dumps(value,sort_keys=True,allow_nan=False).encode())


def profile_choice(fit, review):
    """Reuse a measured correction only on its exact assembled profile.

    A profile can improve while the oblique test fails. This decision never
    changes the base DNA or the separately verified four-camera registration.
    The host must still verify the archive and read back the current pose.
    """
    evidence = fit['evidence']
    trial = evidence.get('jaw')
    item = review.get('items',{}).get('jaw_profile',{})
    if not trial or item.get('keep') is not True or 'aligned_checks' not in evidence:
        return None
    row = trial['profile']
    approval = row.get('approval')
    if not approval or approval!=item.get('report'):
        return None
    if review.get('dna')!=fit['dna'] or review.get('version')!=fit['materials']['version']:
        return None
    _require(row['role']=='profile' and row['locked'] and row['restored']
             and row['visual_review'] and not (row['applied'] or trial['applied'] or row['blocked'])
             and re.fullmatch('[a-f0-9]{64}',trial['key']) and trial['key']==row['key']
             and approval==_stamp({k:v for k,v in row.items() if k!='approval'}),
             'Profile selection does not match the reviewed trial')
    checks=evidence['aligned_checks']
    assembly=evidence['standing']['assembly']
    _require(trial['assembly']==row['assembly']==assembly['full_dna']
             and checks['assembly']==_stamp(assembly)
             and row['dna']==trial['dna']==fit['dna']
             and row['version']==trial['version']==fit['materials']['version']
             and checks['registration']==_stamp(evidence['mounted_views'])
             and trial['protected']=={k:checks['views'][k]['pose'] for k in ('primary','support')},
             'Different portrait assembly or protected poses')
    tests=row['tests']
    _require(tests and tests.keys()==row['release_stations'].keys()==row['inputs'].keys()
             and all(row['release_stations'].values()) and all(
                 not t['regressed'] and (
                     (t['status']=='improved' and t['passed'] and t['gain']>t['repeat_noise'])
                     or (not row['inputs'][k]['target'] and t['status']=='protected'
                         and abs(t['gain'])<=t['repeat_noise'])) for k,t in tests.items())
             and any(k.startswith('chin/') and t['status']=='improved' and t['gain']>t['repeat_noise']
                     for k,t in tests.items()) and all(any(k.startswith(zone+'/') for k in tests)
                     for zone in ('throat','neck','lip','fold','tip')),
             'Incomplete or unsuccessful individual profile tests')
    view=checks['views']['profile']
    return dict(key=trial['key'],approval=approval,role='profile',pose=view['pose'],
                body=view['body'],camera=view['camera'],assembly=checks['assembly'])


def attach(fit, reports, *, unavailable=None):
    """Attach verified local measurements to one identity. No score aggregation.

    The host validates native files and hashes before supplying the reports.
    Clean stock replays and first-person regression fixtures are independent
    identities. Timings are process-local. None of these may approve a mesh.
    """
    child, parent = fit['dna'], fit['parent']
    _require(fit['schema']=='maker-portrait-1' and child!=parent and
             fit['geometry']['sha256']==child and fit['geometry']['parent']==parent and
             fit['materials']['inputs']['dna']==child and fit['materials']['inputs']['parent']==parent,
             'Mismatched geometry or material identity')
    for section in ('runtime','anatomy'):
        _require(fit[section]['dna']==parent,'Mismatched source '+section)
    trials = _value(fit,'regressions/trials')
    if trials:
        _require(trials['dna']==fit['regressions']['dna'] and trials['selected'] is False
                 and not any(v['selected'] for v in trials['items'].values())
                 and set(trials['items'])=={'L22','L23','L24','L25'}
                 and bool(re.fullmatch('[a-f0-9]{64}',trials['proof'])),'Unrelated or applied regression trial')
    version = fit['materials']['version']
    for name,row in reports.items():
        if name=='fresh':
            _require(row['status']=='verified' and not row['selected'] and row['identical'] and
                     bool(re.fullmatch('[a-f0-9]{64}',row['dna'])) and row['dna']!=child,
                     'Unverified fresh identity')
            continue
        if name=='clean':
            _require(row['status']=='verified' and row['identical'] and row['files']>0 and
                     not row['selected'] and bool(re.fullmatch('[a-f0-9]{64}',row['dna'])),
                     'Unverified clean replay')
            continue
        data = row['state'] if name=='viewport' else row
        _require(data['dna']==child and data['version']==version,'Unrelated or stale '+name)
        if name=='selected_views':
            fingerprint=_digest(json.dumps(fit.get('view_choices',{}),sort_keys=True,allow_nan=False).encode())
            _require(row['choices']==fingerprint and 'primary' in row['readback'], 'Outdated view receipts')
        if name=='mounted_views':
            _require(row['assembly']==_digest(json.dumps(reports['standing']['assembly'],sort_keys=True,allow_nan=False).encode())
                     and row['source']==_digest(json.dumps(reports['selected_views'],sort_keys=True,allow_nan=False).encode())
                     and row['choices']==reports['selected_views']['choices'],'Changed assembled camera conditions')
        if name=='aligned_checks':
            _require(row['registration']==_digest(json.dumps(reports['mounted_views'],sort_keys=True,allow_nan=False).encode())
                     and row['assembly']==reports['mounted_views']['assembly']
                     and row['views'].keys()==reports['mounted_views']['views'].keys(),'Misregistered camera checks')
        if name=='profile_surface':
            _require(row['complete'] and not (row['selected'] or row['applied'])
                     and set(row['views'])=={'primary','support','profile','oblique'}
                     and row['geometry']['welds']==92 and row['geometry']['weld_mm']<=.005,
                     'Incomplete profile comparison')
        if name=='iris_sensor':
            _require(row['proof']==reports['iris_response']['digest'] and row['frames']>=84
                     and row['status']=='reproduced' and re.fullmatch('[a-f0-9]{64}',row['readback']),
                     'Mismatched paired iris observations')
        if name=='iris_route':
            paired=reports['iris_response']
            _require(row['proof']==paired['digest'] and row['assembly']==paired['assembly']
                     and row['assembly']==reports['mounted_views']['assembly']
                     and set(row['eyes'])=={'L','R'}, 'Unrelated native iris setup')
            for side,eye in row['eyes'].items():
                _require(not eye['active'] or (eye['controls'] and eye['route']=='enabled'
                         and paired['renderer']==row['renderer'] and paired['checks'][side]['verified']),
                         'Unsupported native iris on '+side)
        if name=='viewport':
            _require(not row['isolated_shader'] and bool(row['streams']),'Missing editor streams')
        if name in ('registration','constrained'):
            _require(row['variable']=='camera' and row['locked_except_camera'] and not row['applied'],
                     'Camera test also changed shape or light')
        if name in ('profile','registered_throat','cheek'):
            _require(row['locked'] and not row['applied'],'Unlocked '+name+' capture')
        if name=='visibility':
            _require(row['exact_rgba'] and set(row['lights'])=={'front','left','right'},
                     'Incomplete light controls')
    failures = dict(unavailable or {})
    _require(not (reports.keys() & failures.keys()),'Ambiguous test state')
    summary = dict(fit,evidence=dict(reports),unavailable=failures)
    if 'jaw_profile' in summary.get('assembly_choices',{}):
        selected=summary['assembly_choices']['jaw_profile']
        reviewed=dict(dna=child,version=version,items=dict(jaw_profile=dict(keep=True,report=selected['approval'])))
        _require(profile_choice(summary,reviewed)==selected,'Different profile layer')
    summary['queue'] = evaluate(summary)
    json.dumps(summary,allow_nan=False)
    return summary


def evaluate(fit):
    """Report the furthest demonstrated step and keep the original evidence by path."""
    items = {}
    active = set(_value(fit,'render/mounted') or ())
    reviewed = set(_value(fit,'render/reviewed') or ())
    seen = 'evidence/selected_views/readback/'
    grooms = _value(fit,'render/grooms') or {}
    pending = fit.get('pending',{})
    held = pending.get('features',{})
    optical = pending.get('optics',{})
    def add(number, title, action, *, sources, mounted=(), live=False, missing=(), scope='fit'):
        key = 'L%02d'%number
        evidence = [path for path in sources if _value(fit,path) is not None]
        fields = sorted(set(mounted)&active)
        complete = bool(mounted) and set(mounted)<=active
        if complete or live:
            state = 'mounted'
        elif fields:
            state = 'partial'
        elif evidence:
            state = 'measured' if any(p.startswith(('evidence/','regressions/','strain/','runtime/',
                                       'anatomy/')) for p in evidence) else 'prepared'
        else:
            state = 'missing'
        items[key] = dict(name=title,state=state,scope=scope,steps=action,paths=evidence,
                          active=fields,missing=sorted(set(missing)|set(mounted)-active))
    def features(*tags):
        return [k for k in held if any(k.split('/')[-1].split('.')[0]==t for t in tags)]
    def optics(*tags):
        return [side+'/'+name for side,values in optical.items() for name in values
                if any(tag in name for tag in tags)]
    def pair(name):
        return [name+'.'+s for s in 'LR']

    sides = 'correctives/side_projections/'
    mounted = ['evidence/mounted_views','evidence/aligned_checks']
    eyes = ['materials/optics/eyes','evidence/eye_checks','evidence/reflections','evidence/film',
            'evidence/film_support','evidence/eye_alignment','evidence/eye_cycle','evidence/eye_macro','evidence/iris_response',
            'evidence/iris_route','evidence/iris_sensor','evidence/iris_parallax','evidence/iris_relief','evidence/iris_overlay', seen+'primary/optics']
    skin = 'materials/skin/'
    profile = ['evidence/jaw','evidence/profile_surface','assembly_choices/jaw_profile']
    add(1,'Throat and fold','Inspect the oblique fold and fixed-camera throat trials',
        sources=[sides+'oblique',sides+'profile','evidence/profile','evidence/constrained','evidence/registered_throat',seen+'profile']+profile)
    add(2,'Jaw and chin','Check the held-out neck rows and both jaw contours',
        sources=[sides+'profile','evidence/registration','evidence/constrained','evidence/registered_throat',seen+'profile']+profile,missing=features('chin','jaw'))
    add(3,'Brow tails','Check each tail against the protected inner brow and lid',
        sources=['correctives/registered','evidence/brow','evidence/combined_brow','evidence/eye_checks',
                 seen+'primary/strands'],live='brow' in reviewed,missing=features('brow'))
    add(4,'Bent normals','Compare pore and crease response against repeated lights',
        sources=[skin+'coverage','evidence/visibility'],mounted=['bent'])
    add(5,'Thickness and curvature','Compare front and back scattering with the uniform control',
        sources=[skin+'shell',skin+'scattering_calibrated','evidence/transport','evidence/surface_response'])
    add(6,'Directional roughness','Check directional highlights during smile and release',
        sources=[skin+'strain','evidence/transport','evidence/surface_response'])
    add(7,'Lip shading','Inspect closed, parted and smiling lip borders',
        sources=[skin+'wet_line','evidence/transport','evidence/surface_response','evidence/lip',seen+'support/makeup'],mounted=['lip_wet','lip_dry'])
    add(8,'Texture residency','Compare matched native page, seam and GPU measurements',
        sources=['evidence/streaming_checks','evidence/viewport'])
    add(9,'Iris relief','Verify parallax and shadows during light and gaze sweeps',
        sources=eyes,mounted=pair('iris_normal'),missing=optics('iris','pupil','gaze'))
    native_eyes = _value(fit,'evidence/iris_route/eyes') or {}
    active_normals = set(native_eyes)=={'L','R'} and all(v['active'] for v in native_eyes.values())
    add(10,'Cornea and iris','Check glints on each smooth cornea against iris fibres',
        sources=eyes+['render/iris_route'],live=active_normals or (
            not native_eyes and 'eyes' in reviewed and 'iris' in reviewed),missing=optics('glint'))
    add(11,'Tear film','Check wet edges through a complete blink',
        sources=eyes+['evidence/lid1','evidence/lid1x'],mounted=pair('wet'),missing=optics('tear'))
    add(12,'Inner eye corners','Inspect vessel scale and lid contact on both sides',
        sources=eyes+['evidence/vessel_control'],mounted=pair('vessel'),missing=optics('visibility','tear'))
    add(13,'Strain and pores','Compare actual pore and follicle travel with strand roots',
        sources=[skin+'strain','strain/regions','evidence/motion','evidence/motion_response',seen+'primary/motion'],
        live='motion' in reviewed,
        scope='source rig' if not _value(fit,'evidence/motion') and _value(fit,'strain/source')==fit['parent'] else 'fit')
    add(14,'Neural material','Inspect held-out clips and matched GPU cost before replacement',
        sources=['runtime/decoder','evidence/streaming_checks/decoder'],scope='source rig')
    add(15,'Iris capture','Check each refracted arc and pupil against the original view',
        sources=eyes,missing=optics('pupil','glint','gaze'))
    add(16,'Groom and iris','Check pitch, forehead coverage and the cheek mark',
        sources=['render/grooms','render/makeup','evidence/eye_checks','evidence/brow','evidence/eye_alignment'],
        live={'iris','brow'}<=reviewed)
    add(17,'Cross-view face','Verify cheeks, lid edges, nose and lip corners separately',
        sources=['correctives/fit/views','evidence/cheek','evidence/lid1','evidence/lid1x','evidence/visibility',
                 'evidence/eye_alignment','evidence/lip','evidence/selected_views']+mounted,
        live='cheek' in reviewed,missing=features('corner','nose','cheek'))
    add(18,'Runtime anatomy','Test live contacts, LOD transitions and isolated cost',
        sources=['anatomy/contacts','anatomy/simulation','evidence/viewport','runtime/calibrated_lods','runtime/coupling_rebind'],scope='source and calibrated transfer')
    add(19,'Shoulder view','Confirm a clear lower nose edge and a registered shoulder',
        sources=['correctives/registered','runtime/body/views','evidence/eye_checks','evidence/calibration',
                 'evidence/protected_camera','evidence/bounce','evidence/combined_bounce',
                 'evidence/film_support','evidence/balanced_bounce',seen+'support']+mounted,
        missing=features('tip')+optics('pupil'))
    add(20,'Clean rebuild','Recheck a clean stock-to-render transfer with both original views',
        sources=['evidence/clean','evidence/fresh','evidence/fresh/readback'],scope='fresh identity')
    add(21,'Body and clothing','Check each pose, camera and garment clearance',
        sources=['runtime/body','evidence/hands','evidence/body_sweep','evidence/standing','evidence/collar_motion','evidence/mounted_pose','render/assembly']+mounted,
        live=bool(_value(fit,'render/assembly')),scope='fit' if _value(fit,'render/assembly') else 'source rig')
    for num,name,test in (
        (22,'Alar shadow','Recheck the lower nose edge, low lid and iris independently'),
        (23,'Smile and lip seal','Verify the upper lip is fixed while both corners rise'),
        (24,'Lower locks','Measure strand tips separately from roots'),
        (25,'Nose bridge','Verify a stable bridge interval with tip fixed')):
        add(num,name,test,sources=['regressions/items/L%02d'%num,'regressions/trials/items/L%02d'%num],scope='regression fixture')
    add(26,'Internal contacts','Test adjacent muscles and organs through continuous motion',
        sources=['anatomy/contacts','anatomy/partition_candidates','anatomy/articulation','evidence/hands','evidence/collar_motion','runtime/coupling_rebind'],scope='source rig')
    add(27,'Chaos Flesh','Check gravity, moving poses and substeps before surface coupling',
        sources=['anatomy/simulation','anatomy/partition_candidates','runtime/coupling_rebind'],scope='source rig')
    add(28,'ML Deformer','Require paired animations and full-surface simulation targets',
        sources=['anatomy/label_evidence','anatomy/partition_candidates','runtime/calibrated_lods','runtime/coupling_rebind'],scope='source and calibrated transfer')
    fuzz = grooms.get('Vellus',{})
    add(29,'Vellus hair','Inspect both silhouettes and LODs in side and back light',
        sources=['render/grooms/Vellus','runtime/vellus'],
        live=bool(fuzz.get('visible') and fuzz.get('transferred') and fuzz.get('curves',0)>0))
    add(30,'Adaptive subdivision','Check deformation, seams, silhouette and shadows per LOD',
        sources=['runtime/surfaces','runtime/calibrated_lods'],scope='source and calibrated transfer')
    return items


def _published(path):
    """Check the adjacent publication receipt. Do not execute code or follow stored paths."""
    path = Path(path)
    _require(path.name=='fit.json','Choose the published fit.json')
    receipt = path.with_name('receipt.json')
    _require(path.stat().st_size<=64*1024*1024 and receipt.stat().st_size<=4*1024*1024,
             'Oversized fit or receipt')
    data = path.read_bytes()
    marker = json.loads(receipt.read_bytes())
    _require(_digest(data)==marker['fit_sha256'],'Different report or unpublished render')
    fit = json.loads(data)
    _require(marker['dna']==fit['dna'] and marker['source']==fit['parent'] and
             marker['fields']['version']==fit['materials']['version'] and
             marker['sha256']==fit['render']['frame'] and
             sorted(marker['fields']['installed'])==fit['render']['mounted'] and
             sorted(marker['makeup'])==fit['render']['makeup'],'Different DNA, materials or render')
    assembly = fit['render'].get('assembly')
    if assembly:
        pose = fit['evidence']['mounted_pose']
        expected = _digest(json.dumps(pose,sort_keys=True,allow_nan=False).encode())
        _require(assembly==marker.get('assembly')==pose['assembly'] and marker.get('pose_sha256')==expected
                 and not pose['holds'] and pose['collar']['count']==92 and pose['collar']['maximum_mm']<=.1
                 and assembly['bound_layout']==fit['evidence']['body_sweep']['bound_layout']
                 and pose['tracks']==fit['evidence']['standing']['tracks'], 'Missing posed collar or hand checks')
    frame = path.with_name('current.png')
    _require(frame.stat().st_size<=256*1024*1024 and _digest(frame.read_bytes())==marker['sha256'],
             'Changed published image')
    result = attach(fit,fit.get('evidence',{}),unavailable=fit.get('unavailable'))
    _require(result['queue']==fit.get('queue'),'Refresh the fit report after changing workers')
    return dict(dna=fit['dna'],frame=marker['sha256'],report=marker['fit_sha256'],items=result['queue'],unavailable=result['unavailable']),fit


def load(path):
    """Check the adjacent publication receipt. Do not execute code or follow stored paths."""
    summary,_ = _published(path)
    return summary


def details(path, expected, item, *, source=0, search='', page=0, limit=8):
    """Read one bounded page of real values. Keep the 64 MB report out of .blend state."""
    summary,report = _published(path)
    _require(expected==summary['report'],'Fit changed. Read the report again')
    _require(item in summary['items'] and type(source) is int and type(page) is int
             and page>=0 and type(limit) is int and 1<=limit<=30,'Invalid evidence request')
    paths = summary['items'][item]['paths']
    _require(0<=source<len(paths),'Unknown evidence source')
    group = paths[source]
    root = _value(report,group)
    words = search.lower().split()
    def values(value,prefix,depth):
        _require(depth<50,'Excessive evidence nesting')
        if isinstance(value,dict) and value:
            for key,child in value.items():
                yield from values(child,prefix+[str(key)],depth+1)
        elif isinstance(value,list) and value:
            if len(value)<=4 and all(type(v) in (float,int,bool) for v in value):
                yield prefix,value
            else:
                for i,child in enumerate(value):
                    yield from values(child,prefix+[str(i)],depth+1)
        else:
            yield prefix,value
    rows = []
    matches = 0
    for parts,value in values(root,[],0):
        label=' / '.join(parts) or group.split('/')[-1]
        if isinstance(value,bool):
            text='Yes' if value else 'No'
        elif value is None:
            text='Unobserved'
        else:
            text=str(value)
        if words:
            line=(label+' '+text).lower()
            if not all(word in line for word in words):
                continue
        if page*limit<=matches<(page+1)*limit:
            rows.append([label[:320],text[:360]])
        matches+=1
    return dict(item=item,group=group,source=source,search=search,rows=rows,matches=matches,
                page=page,pages=(matches+limit-1)//limit,report=expected)
