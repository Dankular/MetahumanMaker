"""One dressed native pose. Validate mounted surfaces independently of the source rig.

The Unreal half of the adapter uses the standard library only. The numerical
side takes the same arrays in centimetres and needs NumPy, SciPy and libigl.
"""
from array import array
import hashlib
from pathlib import Path


def snapshot(unreal, assembly, component, name, directory):
    """Export the component's evaluated transforms and its own LOD0 influence table."""
    if name not in ('Face','Body'):
        raise ValueError('Expected a fitted face or body')
    mesh = unreal.DynamicMesh()
    _,result = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        component.get_editor_property('skeletal_mesh_asset'),mesh,
        unreal.GeometryScriptCopyMeshFromAssetOptions(),unreal.GeometryScriptMeshReadLOD())
    if result!=unreal.GeometryScriptOutcomePins.SUCCESS:
        raise ValueError('Cannot read the native surface')
    query = unreal.GeometryScript_MeshQueries
    _,vs,gap = query.get_all_vertex_positions(mesh,False)
    _,ts,holes = query.get_all_triangle_indices(mesh,False)
    if gap or holes:
        raise ValueError('Missing surface elements')
    v = unreal.GeometryScript_List.convert_vector_list_to_array(vs)
    f = unreal.GeometryScript_List.convert_triangle_list_to_array(ts)
    if len(v)!={'Body':30455,'Face':33845}[name]:
        raise ValueError('Different native topology')
    weights = array('f')
    for i in range(len(v)):
        _,entries,ok = unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(mesh,i)
        if not ok or not entries:
            raise ValueError('Missing skin weights')
        for item in entries:
            weights.extend((i,item.bone_index,item.weight))
    files = {}
    for key,buf in [('weights',weights),('points',array('f',(x for p in v for x in (p.x,p.y,p.z)))),
                    ('triangles',array('i',(x for t in f for x in (t.x,t.y,t.z))))]:
        if buf.itemsize!=4:
            raise ValueError('Unexpected array format')
        path = Path(directory)/(name+'_'+key+'.bin')
        blob = buf.tobytes()
        files[key] = hashlib.sha256(blob).hexdigest()
        if path.exists():
            if path.read_bytes()!=blob:
                raise ValueError('Different native skinning. Use an isolated output directory.')
        else:
            path.write_bytes(blob)
    bones = assembly.rest_skeleton(component)
    live = {}
    for key in bones:
        t = component.get_bone_transform(key)
        p,q,s = t.translation,t.rotation,t.scale3d
        live[key] = [p.x,p.y,p.z,q.x,q.y,q.z,q.w,s.x,s.y,s.z]
    return dict(name=name,files=files,bones=bones,live=live)


def posed(sample, directory, expected):
    """Evaluate native linear skinning without assuming the parent's joint bind matrices."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.spatial.transform import Rotation
    name = sample['name']
    if name not in ('Face','Body'):
        raise ValueError('Different rig surface')
    def data(key,kind):
        raw = (Path(directory)/(name+'_'+key+'.bin')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=sample['files'][key]:
            raise ValueError('Changed native table '+key)
        if key=='points' and hashlib.sha256(raw[:(24049 if name=='Face' else 30455)*12]).hexdigest()!=expected:
            raise ValueError('Different assembly surface')
        return np.frombuffer(raw,kind).reshape(-1,3)
    p = data('points','<f4').astype(float)
    f = data('triangles','<i4')[:,::-1].astype(np.int64)
    rows = sample['bones']
    i,j,w = data('weights','<f4').T
    if (f.min()<0 or f.max()>=len(p) or not np.isfinite(p).all()
            or np.any(w<0) or not np.isfinite(w).all() or np.any(i!=i.astype(int)) or np.any(j!=j.astype(int))):
        raise ValueError('Corrupt skinning data')
    weights = coo_matrix((w,(i.astype(int),j.astype(int))),shape=(len(p),len(rows))).tocsr()
    if not np.allclose(weights.sum(axis=1),1.,atol=.0002):
        raise ValueError('Incomplete native vertex weights')
    def frame(t):
        m = np.eye(4)
        if (len(t)!=10 or not np.isfinite(t).all() or min(t[7:])<=0.
                or not np.isclose(np.linalg.norm(t[3:7]),1.,atol=.0001)):
            raise ValueError('Invalid native transform')
        m[:3,:3] = Rotation.from_quat(t[3:7]).as_matrix()*t[7:]
        m[:3,3] = t[:3]
        return m
    rest = {}
    for key,record in rows.items():
        parent = record['parent']
        if rest and parent not in rest:
            raise ValueError('Unordered reference skeleton')
        rest[key] = rest.get(parent,np.eye(4)) @ frame(record['xyz']+record['xyzw']+record['scale'])
    transform = np.stack([frame(sample['live'][k]) for k in rest])@np.linalg.inv(np.stack(list(rest.values())))
    mats = (weights@transform.reshape(len(rows),16)).reshape(-1,4,4)
    q = (mats[:,:3,:3]@p[...,None])[...,0]+mats[:,:3,3]
    dominant = np.asarray(list(rows))[np.asarray(weights.argmax(axis=1)).ravel()]
    return p,np.ascontiguousarray(q),np.ascontiguousarray(f),dominant


def seam(face, body, *, count=92):
    """Keep the original seam correspondence through the movement."""
    import numpy as np
    from scipy.spatial import cKDTree
    head,current = face[:2]
    rest,points = body[:2]
    distances,other = cKDTree(rest).query(head[:24049])
    ids = np.flatnonzero(distances<=.0005)
    if len(ids)!=count or len(set(other[ids]))!=count:
        raise ValueError('The neck boundary changed')
    error = 10.*np.linalg.norm(current[ids]-points[other[ids]],axis=1)
    if not np.isfinite(error).all():
        raise ValueError('Unverified moving collar')
    return dict(count=len(ids),maximum_mm=float(error.max()),above_01_mm=int((error>.1).sum()),
                above_05_mm=int((error>.5).sum()),maximum_pair=[int(ids[error.argmax()]),int(other[ids[error.argmax()]])])


def exterior_sign(samples, obstacle, signed):
    """Resolve open-surface signs only for points outside the full obstacle bounds.

    Cutting the forearm off the obstacle creates a rim. A distant reaching
    hand can be on the negative side of the nearest rim normal while lying
    completely outside the body's box. Preserve all uncertain interior signs.
    """
    import numpy as np
    if not (samples.shape==(len(signed),3) and obstacle.ndim==2 and obstacle.shape[1]==3
            and len(obstacle) and np.isfinite(samples).all() and np.isfinite(obstacle).all()
            and np.isfinite(signed).all()):
        raise ValueError('Invalid collision bounds')
    outside = np.any((samples<obstacle.min(0)-1.e-6)|(samples>obstacle.max(0)+1.e-6),axis=1)
    return np.where(outside,np.abs(signed),signed)


def contacts(hands, body):
    """Measure hand, forearm and inter-finger contacts for each side separately."""
    import igl.predicates
    import numpy as np
    _,mesh,tri,dominant = body
    result = {}
    for side in 'lr':
        hand = hands.HandSurface(tri,dominant,side)
        check = hand.inspect(mesh)
        if check['below_skin']:
            samples = mesh[hand.ids]
            d,_ = hand._closest(mesh,samples)
            resolved = exterior_sign(samples,mesh[np.unique(hand.obstacle)],d)
            check['exterior_signs'] = int(np.sum(d!=resolved))
            check['below_skin'] = int(np.sum(resolved<0))
            check['clearance_mm'] = float(10.*resolved.min())
        def select(parts):
            return np.array([k.startswith(parts) and k.endswith('_'+side) for k in dominant])
        arm = select(('lowerarm_','wrist_','index_','middle_','pinky_','thumb_','ring_','hand_'))
        upper = select(('upperarm_',))
        arm_tri,other = tri[arm[tri].all(1)],tri[~(arm|upper)[tri].any(1)]
        check['forearm_pairs'] = len(igl.predicates.find_intersections(mesh,arm_tri,mesh,other)[1])
        check['self_pairs'] = len(igl.predicates.find_self_intersections(mesh,hand.surface)[1])
        result[side] = check
    return result


def safe_lowering(rows, *, margin_mm=4.):
    """Return the closest *tested* neutral lowering that clears both sides."""
    import math
    if not 0.<margin_mm<=20.:
        raise ValueError('Unsafe hand clearance')
    def clear(row):
        return bool(row['clothing'] and row['seam']['count']==92
                    and 0.<=row['seam']['maximum_mm']<=.1 and set(row['contacts'])=={'l','r'} and all(
                        not any(side[k] for k in ('below_skin','triangle_pairs','forearm_pairs','self_pairs'))
                        and math.isfinite(side['clearance_mm']) and side['clearance_mm']>=margin_mm
                        for side in row['contacts'].values()))
    candidates = {}
    for value,observed in rows:
        if type(value) not in (int,float) or not .5<=value<=1.:
            raise ValueError('Invalid native arm pose')
        candidates.setdefault(value,[]).append(clear(observed))
    if 1. not in candidates:
        raise ValueError('Missing fully lowered control')
    held = 1.
    for value in sorted(candidates,reverse=True):
        if all(candidates[value]):
            return dict(requested=1.,applied=value,margin_mm=margin_mm,minimum_tested=min(candidates),
                        next_held=None if value==1. else held)
        held = value
    return None


def finger_pose(evidence, source):
    """Transfer local digit rotations to a studio portrait without adopting a disputed wrist.

    Both hand sets must belong to the same observation. This operation does not
    qualify a full camera pose, occluded elbow or forearm correction.
    """
    import math
    selected = evidence['views'][str(source)]
    tracks = {}
    digits = ('thumb','index','middle','ring','pinky')
    for s in 'lr':
        hand = selected['sides'][s]
        measured = hand.get('fingers')
        if not measured:
            return None
        limits = hand['landmarks']
        if (set(measured['holds'])-{'body and hand detector wrists disagree','forearm swing'}
                or measured['protected'] or measured['held_out']!=[4,8,12,16,20]
                or limits['repeats']<3 or len(limits['crops'])<2 or len(limits['turns'])<3
                or len(measured['trial_px'])!=5):
            return None
        for before,after in zip(measured['original_px'],measured['trial_px'],strict=True):
            if not (len(after)==len(before)==4 and 0<=after[-1]<before[-1]
                    and after[-1]<.25*limits['radius_px']):
                return None
        for digit in digits:
            for index in (1,2,3):
                key=f'{digit}_{index:02d}_{s}'
                q=measured['tracks'][key]
                if len(q)!=4 or not math.isclose(math.hypot(*q),1.,abs_tol=1.e-6):
                    raise ValueError('Invalid finger orientation')
                tracks[key]=q
    return dict(observation=source,source=selected['source'],tracks=tracks,
                joint_scope='studio digits',registered_wrist=False)
