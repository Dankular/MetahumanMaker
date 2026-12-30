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


def panel_choice(row, *, dna, version, assembly, camera, pose, tracks, lights, bias, shape):
    """Permit one reviewed lower light at the original standing pose and camera."""
    for key,value in dict(assembly=assembly,camera=camera,pose=pose,tracks=tracks,lights=lights).items():
        _require(row[key]==_stamp(value),'Different studio panel '+key)
    _require(row['version']==version and row['dna']==dna and row['bias']==bias and
             row['shape']==shape, 'Changed subject, panel geometry or exposure')
    power,colour,placement=row['spec']
    _require(0<power<=24 and len(colour)==3 and all(.4<=v<=1. for v in colour) and
             placement in {'camera','figure','wide'}, 'Unexpected panel setting')
    _panel_review(row)
    return power,colour


def _panel_review(row):
    test=row['test']
    _require(row['status']=='reviewed' and row['applied'] is False
             and row['samples']>=6 and not row['samples']%2 and test['eligible'] and
             test['head']['clear'] and test['head_change']<=2. and test['hand_clipping']<=.01 and
             test['paired'] and all(z['passed'] and len(z['gain'])==len(z['repeat'])==3 and
                 all(a>b>=0. for a,b in zip(z['gain'],z['repeat'])) for z in test['paired'].values())
             and all(re.fullmatch('[a-f0-9]{64}',row[k]) for k in ('review','report')),
             'Incomplete body light review')


def panel_receipt(row, observed):
    """Bind the final photograph to the measured lamp and its independent review."""
    _panel_review(row)
    power,colour,_=row['spec']
    _require(observed and observed['shape']==row['shape'] and observed['rgb']==colour and
             abs(observed['candela']-power*row['shape']['gain'])<.0001, 'Studio light changed')
    return dict(observed=observed, review=row['review'], report=row['report'])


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


def check_appearance_pairs(choices, evidence, proof):
    """Check repeat observations independently of the unmodified registration captures."""
    aligned=evidence['aligned_checks']
    sources=evidence['selected_views']['readback']
    groups=choices['appearance']
    _require(proof['signature']==_stamp(choices) and proof['assembly']==aligned['assembly']
             and set(proof['roles'])==set(aligned['views'])==set(sources)
             and set(groups)<=set(sources) and 'primary' in sources, 'Different appearance session')
    frames=set()
    for role,view in proof['roles'].items():
        group=groups.get(role)
        registration=aligned['views'][role]
        source=sources[role]
        _require(view['camera']==registration['camera'] and view['body']==registration['body']
                 and all(view[k]==source[k] for k in ('motion','light_review','makeup')),
                 'Changed appearance registration in '+role)
        if role=='profile' and 'depth_profile' in choices:
            _require(view['offsets']==choices['depth_profile']['offsets'],'Missing profile adjustment')
        elif role!='profile' or 'jaw_profile' not in choices:
            _require(view['pose']==registration['pose'],'Unexpected appearance pose in '+role)
        read=view['readback']
        expected=list(source['strands'])
        if group:
            _require(read and read['signature']==_stamp(group) and read['role']==role
                     and read['assembly']==proof['assembly'] and read['camera']==view['camera']
                     and set(read)-{'role','signature','camera','assembly'}==
                         set(group)-{'role','version','dna','assembly','camera','body'},
                     'Different applied appearance in '+role)
            if 'tail' in group:
                _require(all(read['tail'][k]==group['tail'][k] for k in ('label','token'))
                         and read['tail']['curves']>0, 'Different brow tail in '+role)
                expected.append(group['tail']['label'])
            if 'temple' in group:
                lock=group['temple']
                _require(read['temple']=={k:lock[k] for k in ('label','mode','donor','roots','approval')},
                         'Different temple lock in '+role)
                if lock['mode']=='fitted':
                    expected.append(lock['label'])
            if 'colour' in group:
                _require(all(read['colour'][k]==group['colour'][k] for k in ('approval','controls')),
                         'Different iris correction in '+role)
        else:
            _require(read is None, 'Unrequested appearance in '+role)
        _require(view['layers']==expected and len(expected)==len(set(expected)),
                 'Changed strand coverage in '+role)
        for side in 'LR':
            original=source['optics'][side]['material']
            controls=(group or {}).get('colour',{}).get('controls',{}).get(side,{})
            desired=dict(original,**controls)
            actual=view['optics']['eyes'][side]['material']
            _require(actual.keys()==desired.keys() and all(abs(v-actual[k])<1e-5 for k,v in desired.items()),
                     'Changed optical controls in '+role+' '+side)
            if group and 'colour' in group:
                _require(read['colour']['values'][side]==actual and read['colour']['original'][side]==original,
                         'Inconsistent readback in '+role+' '+side)
        pair=view['frames']
        _require(len(pair)==2 and not frames.intersection(pair)
                 and all(re.fullmatch('[a-f0-9]{64}',v[k]) for v in pair.values() for k in ('metadata','frame'))
                 and len({v['metadata'] for v in pair.values()})==2,'Missing repeat capture in '+role)
        frames.update(pair)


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
    native = _value(fit,'regressions/native')
    if native:
        _require(trials and native['key']==trials['key'] and native['dna']==trials['dna'] and
                 not native['selected'] and native['items'].keys()==trials['items'].keys() and
                 all(entry['selected'] is False and not entry.get('applied') and
                     (entry.get('restored') or not entry.get('exposures')) and
                     all(view['photo']==native['photos'][role] for role,view in entry.get('views',{}).items())
                     for entry in native['items'].values()),'Different regression subject or applied trial')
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
        if name=='style_registration':
            _require('mounted_pose' in reports and 'appearance_checks' in reports and
                     row['selected'] is row['applied'] is False and
                     set(row['views'])=={'primary','support'} and
                     all(row['views'][role]['photo']==fit['correctives']['registered'][role+'_'+str(i)]['reference']
                         for i,role in enumerate(('primary','support'))),
                     'Unrelated face measurements or selected trial')
        if name=='figure_panel':
            _panel_review(row)
            _require('standing' in reports and row['assembly']==_stamp(reports['standing']['assembly']),
                     'Different figure panel assembly')
        if name=='eye_bracket':
            _require('standing' in reports and row['assembly']==_stamp(reports['standing']['assembly']) and
                     not row['applied'] and row['coverage']['restored'] and row['coverage']['iris_mode']==1 and
                     row['coverage']['frames']==sum(row['coverage']['sessions'].values()) and
                     row['coverage']['sessions']==dict(iris=24,sweep=40,contact=88) and
                     set(row['checks'])=={'L','R'} and all(
                         set(v['contact'])=={'home','half','blink','recover'} and
                         set(v['sweep'])=={'look','rake'} for v in row['checks'].values()),
                     'Missing native eye captures or different assembly')
        if name=='groom_lod':
            _require('standing' in reports and row['assembly']==_stamp(reports['standing']['assembly']) and
                     not row['selected'] and not row['applied'] and row['native_lighting_verified'] and
                     row['frames']==18*len(row['records']) and row['cases'].keys()==row['records'].keys() and
                     row['signature']==_stamp({k:v for k,v in row.items() if k!='signature'}),
                     'Unverified groom transitions')
        if name=='vellus':
            _require('standing' in reports and row['assembly']==_stamp(reports['standing']['assembly']) and row['native_lighting_verified']
                     and not row['applied'] and not row['selected'] and row['frames']==len(row['records'])*9
                     and all(set(lights)=={'side','back'} for lights in row['results'].values())
                     and set(row['results'])=={s+'_'+k for s in 'LR' for k in ('cheek','jaw','ear')},
                     'Different vellus geometry or lighting controls')
        if name=='surface_scatter':
            _require('standing' in reports and row['assembly']==_stamp(reports['standing']['assembly']) and
                     ('mounted_views' not in reports or row['assembly']==reports['mounted_views']['assembly']) and
                     row['transient'] and not row['applied'] and row['frames']>0 and
                     re.fullmatch('[a-f0-9]{64}', row['receipt']) and
                     set(row['responses'])==set(row['registered'])=={'closed','parted','smile'} and
                     all(set(zones)=={'lip_outer.L','lip_outer.R','lip_wet.L','lip_wet.R'}
                         for zones in row['registered'].values()),
                     'Incomplete native skin controls or different assembly')
        if name=='profile_depth':
            _require(row['status'] in {'hold','review'} and row['native_verified']==(row['status']=='review')
                     and not (row['selected'] or row['applied']) and
                     set(row['views'])=={'primary','support','profile','oblique'} and
                     row['signature']==_stamp({k:v for k,v in row.items() if k!='signature'}),
                     'Invalid isolated profile-depth comparison')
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
    if 'depth_profile' in summary.get('assembly_choices',{}):
        depth=reports['jaw_depth']
        step=summary['assembly_choices']['depth_profile']
        jaw=summary['assembly_choices']['jaw_profile']
        _require(depth['native_verified'] and not depth['held_out_failures'] and not depth['changed_shared_dna']
                 and depth['signature']==step['review']==_stamp({k:v for k,v in depth.items() if k!='signature'})
                 and step['approval']==jaw['approval'] and step['key']==jaw['key']
                 and step['assembly']==depth['assembly']==jaw['assembly']
                 and step['camera']==jaw['camera']==depth['camera']
                 and step['pose']==jaw['body']==depth['body']
                 and all(depth[k]['locked'] and not depth[k]['blocked'] and not depth[k]['release_failed']
                         and len(depth[k]['tests'])==33 for k in ('observed','connected')),
                 'Stale or unsuccessful contact correction')
    if 'appearance' in summary.get('assembly_choices',{}):
        _require(appearance_choices(summary)==summary['assembly_choices']['appearance'],
                 'Changed appearance choices')
    if 'appearance_checks' in reports:
        proof=reports['appearance_checks']
        _require(proof['digest']==_stamp({k:v for k,v in proof.items() if k!='digest'}),
                 'Changed appearance receipt')
        check_appearance_pairs(summary['assembly_choices'],reports,proof)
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
            'evidence/iris_route','evidence/iris_sensor','evidence/iris_parallax','evidence/iris_relief','evidence/iris_overlay',
            'evidence/iris_mips','evidence/sampled','evidence/sampler_trials','evidence/primary_colour',
            'assembly_choices/appearance/primary/colour','render/appearance/colour', seen+'primary/optics']
    skin = 'materials/skin/'
    profile = ['evidence/jaw','evidence/profile_surface','evidence/jaw_depth','evidence/fold','evidence/fold_confirm','evidence/profile_uncertainty','evidence/profile_limits','evidence/profile_depth','evidence/appearance_checks','assembly_choices/jaw_profile','assembly_choices/depth_profile']
    add(1,'Throat and fold','Inspect the oblique fold and fixed-camera throat trials',
        sources=[sides+'oblique',sides+'profile','evidence/profile','evidence/constrained','evidence/registered_throat',seen+'profile']+profile)
    add(2,'Jaw and chin','Check the held-out neck rows and both jaw contours',
        sources=[sides+'profile','evidence/registration','evidence/constrained','evidence/registered_throat',seen+'profile']+profile,missing=features('chin','jaw'))
    add(3,'Brow tails','Check each tail against the protected inner brow and lid',
        sources=['correctives/registered','evidence/brow','evidence/combined_brow','evidence/eye_checks','evidence/tail',
                 'evidence/appearance_checks','evidence/appearance/views/tail_primary','evidence/appearance/views/tail_support','render/appearance/tail',
                 seen+'primary/strands'],live='brow' in reviewed,missing=features('brow'))
    add(4,'Bent normals','Compare pore and crease response against repeated lights',
        sources=[skin+'coverage','evidence/visibility','evidence/sampled','evidence/sampler_trials','evidence/surface_probes/checks/lighting'],mounted=['bent'])
    add(5,'Thickness and curvature','Compare front and back scattering with the uniform control',
        sources=[skin+'shell',skin+'scattering_calibrated','evidence/transport','evidence/surface_response','evidence/surface_scatter'])
    add(6,'Directional roughness','Check directional highlights during smile and release',
        sources=[skin+'strain','evidence/transport','evidence/surface_response','evidence/surface_scatter'])
    add(7,'Lip shading','Inspect closed, parted and smiling lip borders',
        sources=[skin+'wet_line','evidence/transport','evidence/surface_response','evidence/surface_scatter','evidence/lip','evidence/surface_probes/checks/lip',seen+'support/makeup'],mounted=['lip_wet','lip_dry'])
    add(8,'Texture residency','Compare matched native page, seam and GPU measurements',
        sources=['evidence/streaming_checks','evidence/viewport','evidence/iris_mips','evidence/sampled'])
    add(9,'Iris relief','Verify parallax and shadows during light and gaze sweeps',
        sources=eyes+['evidence/eye_bracket'],mounted=pair('iris_normal'),missing=optics('iris','pupil','gaze'))
    native_eyes = _value(fit,'evidence/iris_route/eyes') or {}
    active_normals = set(native_eyes)=={'L','R'} and all(v['active'] for v in native_eyes.values())
    add(10,'Cornea and iris','Check glints on each smooth cornea against iris fibres',
        sources=eyes+['render/iris_route','render/native_quality'],live=active_normals or (
            not native_eyes and 'eyes' in reviewed and 'iris' in reviewed),missing=optics('glint'))
    add(11,'Tear film','Check wet edges through a complete blink',
        sources=eyes+['evidence/lid1','evidence/lid1x','evidence/lid_contact','evidence/lid_archive','evidence/tear_archive','evidence/eye_bracket'],mounted=pair('wet'),missing=optics('tear'))
    add(12,'Inner eye corners','Inspect vessel scale and lid contact on both sides',
        sources=eyes+['evidence/vessel_control','evidence/caruncle_colour','evidence/eye_bracket'],mounted=pair('vessel'),missing=optics('visibility','tear'))
    add(13,'Strain and pores','Compare actual pore and follicle travel with strand roots',
        sources=[skin+'strain','strain/regions','evidence/motion','evidence/motion_response',seen+'primary/motion'],
        live='motion' in reviewed,
        scope='source rig' if not _value(fit,'evidence/motion') and _value(fit,'strain/source')==fit['parent'] else 'fit')
    add(14,'Neural material','Inspect held-out clips and matched GPU cost before replacement',
        sources=['runtime/decoder','evidence/streaming_checks/decoder'],scope='source rig')
    add(15,'Iris capture','Check each refracted arc and pupil against the original view',
        sources=eyes+['evidence/iris_capture','evidence/iris_extra','evidence/iris_observed','evidence/iris_cross'],missing=optics('pupil','glint','gaze'))
    add(16,'Groom and iris','Check pitch, forehead coverage and the cheek mark',
        sources=['render/grooms','render/makeup','evidence/eye_checks','evidence/brow','evidence/eye_alignment',
                 'evidence/appearance','evidence/appearance_checks','evidence/tail','assembly_choices/appearance','render/appearance'],
        live={'iris','brow'}<=reviewed)
    add(17,'Cross-view face','Verify cheeks, lid edges, nose and lip corners separately',
        sources=['correctives/fit/views','evidence/cheek','evidence/lid1','evidence/lid1x','evidence/visibility',
                 'evidence/eye_alignment','evidence/lip','evidence/selected_views','evidence/appearance_checks','evidence/style_registration']+mounted,
        live='cheek' in reviewed,missing=features('corner','nose','cheek'))
    add(18,'Runtime anatomy','Test live contacts, LOD transitions and isolated cost',
        sources=['anatomy/contacts','anatomy/simulation','evidence/viewport','runtime/calibrated_lods','runtime/coupling_rebind','evidence/coupling'],scope='source and calibrated transfer')
    add(19,'Shoulder view','Confirm a clear lower nose edge and a registered shoulder',
        sources=['correctives/registered','runtime/body/views','evidence/eye_checks','evidence/calibration',
                 'evidence/protected_camera','evidence/bounce','evidence/combined_bounce',
                 'evidence/film_support','evidence/balanced_bounce','evidence/appearance_checks','evidence/style_registration/views/support',seen+'support']+mounted,
        missing=features('tip')+optics('pupil'))
    add(20,'Clean rebuild','Recheck a clean stock-to-render transfer with both original views',
        sources=['evidence/clean','evidence/fresh','evidence/fresh/readback'],scope='fresh identity')
    add(21,'Body and clothing','Check each pose, camera and garment clearance',
        sources=['runtime/body','evidence/hands','evidence/body_sweep','evidence/standing','evidence/collar_motion','evidence/mounted_pose','evidence/figure_panel','render/figure_panel','render/assembly']+mounted,
        live=bool(_value(fit,'render/assembly')),scope='fit' if _value(fit,'render/assembly') else 'source rig')
    for num,name,test in (
        (22,'Alar shadow','Recheck the lower nose edge, low lid and iris independently'),
        (23,'Smile and lip seal','Verify the upper lip is fixed while both corners rise'),
        (24,'Lower locks','Measure strand tips separately from roots'),
        (25,'Nose bridge','Verify a stable bridge interval with tip fixed')):
        add(num,name,test,sources=['regressions/items/L%02d'%num,'regressions/trials/items/L%02d'%num,'regressions/native/items/L%02d'%num],scope='regression fixture')
    add(26,'Internal contacts','Test adjacent muscles and organs through continuous motion',
        sources=['anatomy/contacts','anatomy/partition_candidates','anatomy/articulation','evidence/hands','evidence/collar_motion','runtime/coupling_rebind','evidence/coupling','evidence/coupling/muscles','evidence/coupling/envelopes','evidence/coupling/shoulders'],scope='source rig')
    add(27,'Chaos Flesh','Check gravity, moving poses and substeps before surface coupling',
        sources=['anatomy/simulation','anatomy/partition_candidates','runtime/coupling_rebind','evidence/coupling','evidence/coupling/dynamic','evidence/coupling/folds'],scope='source rig')
    add(28,'ML Deformer','Require paired animations and full-surface simulation targets',
        sources=['anatomy/label_evidence','anatomy/partition_candidates','runtime/calibrated_lods','runtime/coupling_rebind','evidence/coupling'],scope='source and calibrated transfer')
    fuzz = grooms.get('Vellus',{})
    add(29,'Vellus hair','Inspect both silhouettes and LODs in side and back light',
        sources=['render/grooms/Vellus','runtime/vellus','evidence/vellus','evidence/groom_lod'],
        live=bool(fuzz.get('visible') and fuzz.get('transferred') and fuzz.get('curves',0)>0))
    add(30,'Adaptive subdivision','Check deformation, seams, silhouette and shadows per LOD',
        sources=['runtime/surfaces','runtime/calibrated_lods','evidence/coupling/coarse'],scope='source and calibrated transfer')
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
    if 'appearance' in fit.get('assembly_choices',{}):
        layers=marker.get('appearance_layers')
        group=fit['assembly_choices']['appearance'].get(marker.get('view_role'))
        _require(layers==fit['render'].get('appearance') and
                 ((group and layers and _stamp(group)==layers['signature']) or not (layers or group))
                 and marker['grooms']==fit['render']['grooms'],'Changed appearance readback')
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


def appearance_choices(fit):
    """Select reviewed additions on their own registered camera. Never infer the opposite side."""
    evidence = fit['evidence']
    reviewed = evidence.get('appearance')
    aligned = evidence.get('aligned_checks')
    if not reviewed or not aligned:
        return {}
    _require(not reviewed['applied'] and aligned['assembly']==_stamp(evidence['standing']['assembly'])
             and aligned['registration']==_stamp(evidence['mounted_views']),
             'Unverified appearance host')
    result = {}
    for key, row in reviewed['views'].items():
        name, role = key.split('_')
        view = aligned['views'][role]
        _require(row['role']==role and row['dna']==fit['dna']==reviewed['dna']
                 and row['version']==fit['materials']['version']==reviewed['version'],
                 'Stale appearance selection')
        if name == 'tail':
            trials = evidence['tail']['views']
            source = trials[role+'.'+row['side']]
            binding = row['trial_state']
            _require(row['visual_approval'] and source['restored'] and not source['shared']
                     and not source['selected'] and not source['applied']
                     and source['signature']==row['measurement'] and row['token']==source['token']==binding['token']
                     and source['hold']==row['retained_warnings'] and source['independent_inner']['verified']
                     and source['independent_inner']['maximum_px']<=.20
                     and all(check['tests'][region]['passed'] for check in source['registered'].values()
                             for region in ('outer','crest'))
                     and len(source['registered'])==3 and binding['visible'] and binding['transferred']
                     and binding['label']==row['label'] and binding['curves']>0,
                     'Unrelated brow trial or missing independent protection')
        elif name == 'temple':
            _require(row['approval']==_stamp({k:v for k,v in row.items() if k!='approval'})
                     and row['assembly']==view['assembly'] and row['camera']==view['camera']
                     and row['pose']==view['body'] and row['visual_review'] and row['restored']
                     and len(row['frames'])==7 and row['roots']==row['stats']['count']
                     and row['mode'] in ('fitted','hidden') and not row['applied'],
                     'Different temple, pose or unreviewed style')
            if row['mode']=='fitted':
                observed = [a['tests'] for a in row['measurements'] if a['status']=='measured']
                _require(role=='primary' and len(observed)>=6 and all(
                    tests['width']['status']==tests['outer']['status']=='improved'
                    and all(q['status']!='regressed' for q in tests.values()) for tests in observed),
                    'Measured temple edges did not improve')
        elif name == 'colour':
            _require(role=='primary' and row==evidence['primary_colour']
                     and row['approval']==_stamp({k:v for k,v in row.items() if k!='approval'})
                     and row['assembly']==view['assembly'] and row['camera']==view['camera']
                     and row['pose']==view['pose'] and row['source']==fit['materials']['manifest']
                     and row['status']=='measured_primary' and row['coverage']['restored']
                     and row['coverage']['original_maps'] and row['coverage']['frames']>=6
                     and set(row['controls'])==set(row['checks'])=={'L','R'}
                     and all(s['eligible'] and s['iris']['status']==s['contrast']['status']=='closer'
                             for s in row['checks'].values()), 'Different or unsupported iris calibration')
        else:
            raise ValueError('Unknown appearance layer')
        group = result.setdefault(role,dict(role=role,dna=row['dna'],version=row['version'],
                                           assembly=aligned['assembly'],camera=view['camera'],body=view['body']))
        group[name] = row
    return result
