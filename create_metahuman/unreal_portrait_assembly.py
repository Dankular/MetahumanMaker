"""Calibrated body import on a transient MetaHuman. No editor import at module load."""
import hashlib
import json
from pathlib import Path


def _stamp(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _check(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError('Different calibrated assembly file '+path.name)
    return data


def prepare(unreal, editor, worker, character, root, measured, *, dna, parent):
    """Call on a duplicate in edit mode before spawning its preview."""
    root = Path(root)
    if (character.get_outermost().get_path_name()!='/Engine/Transient'
            or not editor.is_object_added_for_editing(character)
            or measured['status']!='verified_in_isolation' or measured['dna']!=dna
            or measured['parent']!=parent or measured['checked']['matched']!=92
            or measured['checked']['max_weld_mm']>.005):
        raise ValueError('Use an isolated verified body and head')
    plan = json.loads(_check(root/'plan.json',measured['plan']))
    receipt = json.loads(_check(root/'confirmed.json',measured['proof']))
    if (not plan['dna']==dna or not plan['parent']==parent or plan['sha256']!=measured['full_dna']
            or plan['worker']!=measured['worker'] or plan['targets']!=measured['controls']
            or plan['proof']['layout']!=measured['layout']
            or receipt['plan']!=measured['plan'] or receipt['imported']!=plan['sha256']
            or receipt['active']['target']!=plan['targets']):
        raise ValueError('Stale native calibration')
    path = root/'collar.dna'
    _check(path,plan['sha256'])
    if (measured.get('rebound')!=plan.get('binding') or
            measured.get('bound_layout')!=plan.get('binding',{}).get('layout')):
        raise ValueError('Different collar influence map')
    current = worker.replay(editor,character,plan)
    if current!=receipt['active']:
        raise ValueError('The solver did not reproduce the imported body')
    params = unreal.ImportFromDNAParams()
    params.import_whole_rig = True
    result = editor.import_from_face_dna(character,path.as_posix(),params)
    if result!=unreal.ImportErrorCode.SUCCESS:
        raise RuntimeError(str(result))
    return dict(plan=measured['plan'],full_dna=plan['sha256'],dna=dna,parent=parent,
                measured=_stamp(measured),layout=measured['layout'])


def bind_eyes(unreal, character, face):
    """Some fresh heads keep editable eyes on the transient mesh, with empty component slots."""
    if character.get_outermost().get_path_name()!='/Engine/Transient':
        raise ValueError('Only a private preview can bind its eye overrides')
    slots=list(map(str,face.get_material_slot_names()))
    names=('eyeLeft_shader_shader','eyeRight_shader_shader')
    if not all(slots.count(k)==1 for k in names):
        raise ValueError('Unexpected optical slots')
    indices=[slots.index(k) for k in names]
    before=list(face.get_materials())
    eyes=[before[i] for i in indices]
    if eyes[0]==eyes[1] or not all(isinstance(m,unreal.MaterialInstanceDynamic) for m in eyes):
        raise ValueError('Require independent editable eyes')
    original=list(face.get_editor_property('override_materials'))
    for i in indices:
        if i>=len(original) or not original[i]:
            face.set_material(i,before[i])
    assigned=list(face.get_editor_property('override_materials'))
    if list(face.get_materials())!=before or any(assigned[i]!=before[i] for i in indices):
        raise ValueError('A transient eye material was replaced')
    return True


def rest_skeleton(component):
    bones = {}
    for i in range(component.get_num_bones()):
        name = str(component.get_bone_name(i))
        t = component.get_ref_pose_transform(i)
        p,q,s = t.translation,t.rotation,t.scale3d
        bones[name] = dict(xyz=[p.x,p.y,p.z],xyzw=[q.x,q.y,q.z,q.w],scale=[s.x,s.y,s.z],
                           parent=str(component.get_parent_bone(name)))
    return bones


def verify(editor, worker, face, body, ticket, measured):
    """Read from the spawned components. Reject a cached old body or substituted head."""
    if ticket['measured']!=_stamp(measured) or face.get_num_bones()!=875 or body.get_num_bones()!=342:
        raise ValueError('Different assembly binding')
    def fingerprint(component,count):
        mesh = component.get_editor_property('skeletal_mesh_asset')
        positions = editor.get_mesh_data_for_conforming(mesh)[0]
        if (count==24049 and len(positions)!=33845) or (count==30455 and len(positions)!=count):
            raise ValueError('Unexpected component topology')
        return worker.surface_hash([(p.x,p.y,p.z) for p in positions[:count]],count)
    bones = rest_skeleton(body)
    current = dict(face=fingerprint(face,24049),body=fingerprint(body,30455),skeleton=_stamp(bones))
    if any(v!=measured[k] for k,v in current.items()):
        raise ValueError('Wrong native surface or rest pose '+','.join(k for k in current if measured[k]!=current[k]))
    if measured['checked']['spans']!=worker.spans(bones):
        raise ValueError('Unexpected live body span')
    if measured.get('rebound'):
        if (measured['rebound']['source_layout']!=measured['layout']
                or measured['rebound']['welds']!=92 or measured['rebound']['other_skin_rows']!=23957):
            raise ValueError('Different fitted collar weights')
        current['bound_layout']=measured['bound_layout']
    return dict(ticket,**current,matched=measured['checked']['matched'],
                max_weld_mm=measured['checked']['max_weld_mm'],version=measured['version'])


def standing_tracks(source, recipient, arm_pose, *, digits=None):
    """Keep arm rotations only when the parent, bind axes and scales still agree.

    Rest lengths and translations come from the calibrated rig. All hip
    scale tracks are intentionally omitted because the body already fits.
    """
    import math
    if set(source)!=set(recipient):
        raise ValueError('Changed body hierarchy')
    arms = {k:v for k,v in arm_pose.items() if k.startswith(('clavicle_','upperarm_','lowerarm_','hand_'))}
    required = {joint+'_'+s for joint in ('clavicle','upperarm','lowerarm','hand') for s in 'lr'}
    if set(arms)!=required:
        raise ValueError('Incomplete arm rotations')
    digits = digits or {}
    fingers = {f'{d}_{i:02d}_{s}' for s in 'lr' for d in ('thumb','index','middle','ring','pinky') for i in (1,2,3)}
    if not digits.keys()<=fingers:
        raise ValueError('Unexpected finger track')
    tracks = {**arms,**digits}
    for k,q in tracks.items():
        a,b = source[k],recipient[k]
        if (a['parent']!=b['parent'] or math.dist(a['scale'],b['scale'])>1.e-6
                or math.dist(a['xyzw'],b['xyzw'])>1.e-5 or len(q)!=4 or not math.isclose(math.hypot(*q),1.,abs_tol=1.e-5)):
            raise ValueError('Refit body pose for '+k)
    return tracks


def _offset(a,b):
    if len(a)!=len(b) or len(a)!=3:
        raise ValueError('Expected two world positions in centimetres')
    return [x-y for x,y in zip(a,b)]


def _near(a,b,epsilon,message):
    import math
    if not math.dist(a,b)<=epsilon:
        raise ValueError(message)


def _translated(a,delta):
    return [x+y for x,y in zip(a,delta,strict=True)]


def _arrive(reference, actual, shift):
    """Treat the second eye as a veto. Never centre a camera on an average error."""
    for side in 'LR':
        a,b = reference[side],actual[side]
        ra,rb = a['rotation'],b['rotation']
        if len(ra)!=4 or len(rb)!=4:
            raise ValueError('Missing eye orientation')
        if sum(x*y for x,y in zip(ra,rb))<0:
            rb = [-x for x in rb]
        _near(ra,rb,1.e-5,'Camera cannot repair a different eye pose')
        _near(_offset(b['translation'],a['translation']),shift,.001,'Non-rigid eye registration')


def bind_views(source, observations, assembly, *, choices, shift_cm):
    """Transfer independent camera origins on a verified body. Never rotate or change focal length.

    Observe the assembled pose twice without moving the camera. The two eyes
    and the eye lamp must give the same rigid translation. Neck rotations
    mean this can differ between poses. The rest-vector check is a guard
    against applying a correspondence from the wrong actor.
    """
    if (observations['source']!=_stamp(source) or assembly!=observations['assembly']
            or observations['choices']!=source['choices'] or source['choices']!=_stamp(choices)
            or source['dna']!=assembly['dna'] or source['version']!=assembly['version']
            or assembly['matched']!=92 or assembly['max_weld_mm']>.005
            or set(source['readback'])!=set(observations['views']) or 'primary' not in source['readback']):
        raise ValueError('Different calibrated body, face, views or choices')
    nominal = shift_cm
    mounts = {}
    for role, base in source['readback'].items():
        pair = observations['views'][role]
        first,second = pair['control'],pair['repeat']
        camera = first['camera']
        if (first!=second or camera['role']!=role or first['pose']!=base['pose']
                or set(base['lights'])!=set(first['lights'])):
            raise ValueError('Unstable exposure for '+role)
        shift = _offset(first['optics']['L']['translation'],base['optics']['L']['translation'])
        _near(nominal,shift,.1,'Unexpected registration on the calibrated body')
        _arrive(base['optics'],first['optics'],shift)
        fixed = {}
        attached = {}
        for label,lamp in base['lights'].items():
            position = lamp['position']
            witness = first['lights'][label]['position']
            if role=='support' and label=='Portrait soft key' and 'support_light' in choices:
                position = choices['support_light']['trial']['binding']['panel']['original']['position']
            if label.startswith('Portrait weak '):
                _near(position,witness,.001,'Unregistered fill')
                fixed[label] = position
            else:
                _near(_translated(position,shift),witness,.001,'Moved temporary light')
                attached[label] = position
        if 'Portrait eye reflection' not in attached:
            raise ValueError('Require a third independent registration point')
        mounts[role] = dict(pose=base['pose'],body=first['body'],source=_stamp(camera),
            origin=camera['at'],shift_cm=shift,at=_translated(camera['at'],shift),
            relative=attached,world=fixed,eyes={s:{k:v[k] for k in ('translation','rotation')}
                for s,v in base['optics'].items()})
    return dict(dna=source['dna'],version=source['version'],source=_stamp(source),
        assembly=_stamp(assembly),choices=source['choices'],observations=_stamp(observations),views=mounts)


def mount_view(unreal, registered, assembly, camera, spawned):
    """Match the calibrated vectors once per new set of transient portrait lamps."""
    if registered['assembly']!=_stamp(assembly) or registered['dna']!=assembly['dna']:
        raise ValueError('Different assembled actor')
    record = registered['views'][camera['role']]
    if record['source']!=_stamp(camera):
        raise ValueError('Camera differs from the original support pose')
    actors = {a.get_actor_label():a for a in spawned if a.get_component_by_class(unreal.LightComponent)}
    relative = record['relative']
    world = record['world']
    def xyz(label):
        p = actors[label].get_actor_location()
        return [p.x,p.y,p.z]
    if not (relative.keys() | world.keys())<=actors.keys():
        raise ValueError('Missing portrait lamps')
    anchor = 'Portrait eye reflection'
    shift = _offset(xyz(anchor),relative[anchor])
    # Newly spawned arms can change the head height slightly before the
    # native pose settles. Never change focal length to hide a pose change.
    _near(shift,record['shift_cm'],.005,'Different head position for this pose')
    for key,point in relative.items():
        _near(xyz(key),_translated(point,shift),.001,'Changed position of '+key)
    for key,point in world.items():
        _near(xyz(key),point,.001,'Expected an unshifted portrait fill')
    for key,point in world.items():
        location = _translated(point,shift)
        actors[key].set_actor_location(unreal.Vector(*location),False,True)
        _near(xyz(key),location,.0001,'Failed to translate the fill')
    return dict(record,at=_translated(camera['at'],shift),shift_cm=shift,
                camera=dict(camera,at=_translated(camera['at'],shift)),assembly=registered['assembly'])


def verify_view(mount, pose, body, optics, lamps, *, source_lights):
    """Check settled eyes and lamp positions without altering the view or its subject."""
    if pose!=mount['pose'] or body!=mount['body']:
        raise ValueError('Different pose on registered actor')
    _arrive(mount['eyes'],optics,mount['shift_cm'])
    if lamps.keys()!=source_lights.keys():
        raise ValueError('Different portrait light set')
    for key,source in source_lights.items():
        actual = lamps[key]
        _near(actual['position'],_translated(source['position'],mount['shift_cm']),.001,
              'Changed vector to '+key)
        if {k:v for k,v in actual.items() if k!='position'}!={k:v for k,v in source.items() if k!='position'}:
            raise ValueError('Different lamp settings for '+key)
    return dict(shift_cm=mount['shift_cm'],at=mount['at'],camera=_stamp(mount['camera']),
                pose=pose,body=body,lights=sorted(lamps),assembly=mount['assembly'])


def patch_motion(control, candidate, repeat, points, *, radius=45, travel=16):
    """Measure separate image-plane residuals, in original pixels, without any warp.

    The first patch comes from the pre-assembly render. The next two images
    are independent captures with the registered camera. A missing patch,
    weak contrast or displacement at the search boundary is unobserved.
    """
    import numpy as np
    from scipy.signal import correlate
    from scipy.ndimage import gaussian_filter
    if (len(control.shape)!=2 or any(a.shape!=control.shape or a.dtype!=np.uint8
            for a in (control,candidate,repeat)) or not 8<=radius<=128 or not 3<=travel<=128):
        raise ValueError('Three congruent single-channel 8-bit images required')
    h,w=control.shape
    result={}
    def detail(img):
        image=np.asarray(img,dtype=np.float64)
        return gaussian_filter(image,.7)-gaussian_filter(image,3.)
    def measure(first,next_image):
        patch=detail(first)[travel:-travel,travel:-travel]
        patch-=np.mean(patch)
        energy=np.sqrt(np.sum(patch*patch))
        if energy<patch.size**.5:
            return dict(reason='insufficient contrast')
        y=detail(next_image)
        def window(a):
            p=np.pad(a.cumsum(0).cumsum(1),((1,0),(1,0)))
            d=2*radius+1
            return p[d:,d:]+p[:-d,:-d]-p[d:,:-d]-p[:-d,d:]
        denom=np.sqrt(np.maximum(0.,window(y*y)-window(y)**2/patch.size))
        surface=correlate(y,patch,mode='valid',method='fft')/np.maximum(energy*denom,1.e-10)
        v,u=np.unravel_index(surface.argmax(),surface.shape)
        peak=float(surface[v,u])
        if peak<.70 or min(u,v)<=0 or max(u,v)>=2*travel:
            return dict(reason='weak or clipped correspondence',correlation=peak)
        def offset(a,b,c):
            return float(.5*(a-c)/(a-2*b+c)) if a+c<2*b else 0.
        x=float(u-travel)+offset(*surface[v,u-1:u+2])
        y=float(v-travel)+offset(*surface[v-1:v+2,u])
        return dict(dx=x,dy=y,shift_px=float(np.hypot(x,y)),correlation=peak)
    d=radius+travel
    for name,p in points.items():
        x,y=map(round,p)
        if min(x,y,w-1-x,h-1-y)<d:
            result[name]=dict(observed=False,reason='outside frame')
            continue
        a,b,c=(image[y-d:y+d+1,x-d:x+d+1] for image in (control,candidate,repeat))
        measurements = dict(first=measure(a,b),second=measure(a,c),noise=measure(b,c))
        observed=all('shift_px' in m for m in measurements.values())
        result[name]=dict(observed=observed,centre=[int(x),int(y)],**measurements)
    return result
