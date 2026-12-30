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
