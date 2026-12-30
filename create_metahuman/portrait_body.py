"""Calibrate native body constraints against a registered body rig.

A projected hip joint span is not a girth. Use a sweep of the installed
parametric model to measure that response with height and arms held.
Keep author-selected morphology separate from photographic measurements.
"""
import math


STYLE = 'Masculine/Feminine'
BASE_LOCKS = ('Height','Upper Arm Length','Lower Arm Length','Neck Length','Neck',
              'Neck Base','Across Shoulder')


def request(body, *, direction, limit=1.75):
    """Build a bounded calibration request from an independently supported pose fit."""
    hip = body['bilateral']['hip']
    shoulder = body['bilateral']['shoulder']
    if (direction not in ('positive','negative') or not .1<=limit<=2.
            or not .96<=hip['applied']<=1.04 or not .96<=shoulder['applied']<=1.04):
        raise ValueError('Unrecognized native body bounds')
    if hip['reason']!='supported' or hip['applied']==1.:
        return None
    if sum(not row['holds'] and not row['native_disagreement'] and row['apparel_components']>0
           for row in body['views'])<2:
        return None
    # A supported shoulder change has its own existing scale tracks. Do not
    # assert an across-shoulder target without solving the 3D span as well.
    if shoulder['applied']!=1.:
        return None
    sign = 1. if direction=='positive' else -1.
    return dict(hip_span=float(hip['applied']), shoulder_span=1., direction=direction,
                sample=[0.,sign*min(1.,limit/2),sign*limit], locks=list(BASE_LOCKS),
                # Never multiply a new native width by the old preview scale.
                replace_scale=['pelvis','spine_01','thigh_l','thigh_r'])


def controls(editor, character, base, locks, amount):
    """Evaluate the model on an unsaved trial object. Never touch the active source."""
    if not (character.get_name().startswith('LocalRigValidation') or
            character.get_outermost().get_path_name()=='/Engine/Transient'):
        raise ValueError('An isolated character is required')
    if tuple(locks)!=BASE_LOCKS or not -2.<=amount<=2.:
        raise ValueError('Unsupported native trial')
    constraints = list(editor.get_body_constraints(character,True))
    targets = {key:float(base[key]) for key in locks}
    targets[STYLE] = float(amount)
    if not set(targets)<={str(c.name) for c in constraints}:
        raise ValueError('Missing native body constraints')
    for constraint in constraints:
        key = str(constraint.name)
        constraint.set_editor_property('is_active',key in targets)
        if key in targets:
            value = targets[key]
            if not constraint.min_measurement<=value<=constraint.max_measurement:
                raise ValueError('Constraint outside the body model '+key)
            constraint.set_editor_property('target_measurement',value)
    editor.set_body_constraints(character,constraints)
    editor.commit_body_state(character)
    measured = {str(c.name):c.target_measurement for c in editor.get_body_constraints(character,True)}
    lost = [k for k,v in targets.items() if not math.isclose(v,measured[k],abs_tol=.02)]
    if lost:
        raise ValueError('Unmet native constraints '+str(lost))
    return dict(target=targets,measured=measured)


def spans(bones):
    """Measure the centres of opposing joints in cm after evaluating the entire hierarchy."""
    pos,rot,scale = {},{},{}
    for name,row in bones.items():
        parent = row['parent']
        if name!='root' and parent not in pos:
            raise ValueError('Unordered native body')
        p = pos.get(parent,(0.,0.,0.))
        s = scale.get(parent,(1.,1.,1.))
        x,y,z,w = rot.get(parent,(0.,0.,0.,1.))
        a,b,c,d = row['xyzw']
        if not math.isclose(math.hypot(a,b,c,d),1.,abs_tol=1.e-5):
            raise ValueError('Invalid native rotation')
        rot[name] = (w*a+x*d+y*c-z*b,w*b+y*d+z*a-x*c,w*c+z*d+x*b-y*a,w*d-x*a-y*b-z*c)
        scale[name] = [j*k for j,k in zip(s,row['scale'],strict=True)]
        u,v,t = [j*k for j,k in zip(s,row['xyz'],strict=True)]
        i,j,k = 2*(y*t-z*v),2*(z*u-x*t),2*(x*v-y*u)
        pos[name] = [p[0]+u+w*i+y*k-z*j,p[1]+v+w*j+z*i-x*k,p[2]+t+w*k+x*j-y*i]
    result = {k:math.dist(pos[k+'_l'],pos[k+'_r']) for k in ('thigh','upperarm')}
    if not 8.<result['thigh']<42. or not 19.<result['upperarm']<64.:
        raise ValueError('Native joint span units')
    return result


def estimate(plan, evaluated):
    """Interpolate only inside a measured monotone response. Preserve the active identity on failure."""
    values = plan['sample']
    if len(evaluated)!=3 or [row['amount'] for row in evaluated]!=values:
        raise ValueError('Different native sweep')
    target = evaluated[0]['spans']['thigh']*plan['hip_span']
    baseline = evaluated[0]['spans']['upperarm']
    coefficients = [row['spans']['thigh'] for row in evaluated]
    side = math.copysign(1.,target-coefficients[0])
    if not all(side*(b-a)>.001 for a,b in zip(coefficients,coefficients[1:])):
        return dict(hold='No matching native response')
    amount = values[-1]
    clipped = side*(target-coefficients[-1])>0.
    for i,(a,b) in enumerate(zip(coefficients,coefficients[1:])):
        if side*(b-target)>=0.:
            amount = values[i]+(target-a)/(b-a)*(values[i+1]-values[i])
            break
    return dict(amount=amount, hip_cm=target, clipped=clipped, shoulder_cm=baseline,
                initial_hip_cm=coefficients[0], trials=coefficients)


def bind_collar(reader,data,*,native,body,body_joints,portrait_joints,parents,bind_rot,
                triangles,seal_tolerance_mm=.005):
    """Retarget an existing calibrated head to another body without resculpting it.

    Native mesh and pivot imports must use DNA's XYZ (Y is up), cm. Solve
    every head LOD and preserve all animation, topology and UV data. Only the
    neck may depart from a rigid translation of the original fitted portrait.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    if __package__:
        from . import portrait_dna_writer as writer
        from .portrait_dna import parts_from, layout_digest
    else:
        import portrait_dna_writer as writer
        from portrait_dna import parts_from, layout_digest
    if not 0<seal_tolerance_mm<=.01:
        raise ValueError('Unsafe seam threshold')
    _,names,_,(_,_,old) = reader['read_face'](data)
    layout=layout_digest(reader,data)
    parts=parts_from(reader,data)
    count=len(names)
    if (len(parts)!=len(native) or len(parts)!=8 or np.shape(bind_rot)!=(count,3,3)
            or np.shape(parents)!=(count,) or names[0]!='spine_04' or 'head' not in names):
        raise ValueError('Unexpected face binding')
    def xyz(rows):
        v=np.asarray([rows[k] for k in names],dtype=float)
        if v.shape!=(count,3) or not np.isfinite(v).all():
            raise ValueError('Invalid native pivots')
        return v
    source,target=xyz(portrait_joints),xyz(body_joints)
    def local(q):
        out=np.einsum('nji,nj->ni',bind_rot[parents],q-q[parents])
        out[0]=q[0]
        return out
    if np.max(abs(local(source)-old[:,:3]))>1.e-4:
        raise ValueError('Native portrait pose differs from the selected DNA')
    pivot=names.index('head')
    delta=target[pivot]-source[pivot]
    if np.linalg.norm(delta)>3.:
        raise ValueError('Different head origin')
    skull=np.zeros(count,dtype=bool)
    skull[pivot]=True
    for i in range(1,count):
        skull[i]|=skull[parents[i]]
    if any(not skull[names.index('FACIAL_'+k)] for k in ('L_Eye','R_Eye','C_Chin')):
        raise ValueError('Facial features are outside the head branch')
    fitted=source+delta
    fitted[~skull]=target[~skull]
    moves=local(fitted)
    # Copy original local values below the head to avoid floating-point churn.
    protected=skull.copy()
    protected[pivot]=False
    if np.max(abs(moves[protected]-old[protected,:3]))>1.e-4:
        raise ValueError('Portrait pose changed')
    moves[protected]=old[protected,:3]
    new_body=np.asarray(body,dtype=float)
    if new_body.ndim!=2 or new_body.shape[1]!=3 or not np.isfinite(new_body).all():
        raise ValueError('Bad native body surface')
    tree=cKDTree(new_body)
    head0=np.asarray(native[0])[:len(parts[0]['head'])]
    seam=tree.query(head0)[0]*10.<=seal_tolerance_mm
    if int(seam.sum())!=92:
        raise ValueError('Incomplete native neck boundary')
    start=float(head0[seam,1].max())+.4
    end=float(fitted[names.index('FACIAL_C_Chin'),1])-2.
    if not 3.<end-start<12.:
        raise ValueError('Check chin and collar units')
    assembled=[]
    reports=[]
    for level,group in enumerate(parts):
        head=group['head']
        surface=np.asarray(native[level],dtype=float)
        lod=np.vstack(list(group.values()))
        if lod.shape!=surface.shape or not np.isfinite(surface).all():
            raise ValueError('Changed native LOD order or vertex count')
        fixed=lod.astype(float)+delta
        goal=surface[:len(head)]
        t=np.clip((end-goal[:,1])/(end-start),0.,1.)
        w=(t*t*(3.-2.*t))[:,None]
        candidate=fixed.copy()
        candidate[:len(head)]+=w*(goal-fixed[:len(head)])
        candidate=candidate.astype(np.float32)
        residual=10*np.linalg.norm(candidate-fixed,axis=1)
        if (residual[len(head):].max(initial=0.)>.001 or
                residual[:len(head)][t==0].max(initial=0.)>.001 or residual.max()>20.):
            raise ValueError('Non-rigid change outside the collar or excessive correction')
        if not level:
            a,b,c=fixed[triangles].transpose(1,0,2)
            norm=np.cross(b-a,c-a)
            x,y,z=candidate[triangles].astype(float).transpose(1,0,2)
            dot=np.sum(np.cross(y-x,z-x)*norm,axis=1)
            area=np.sum(norm**2,axis=1)
            if np.any((area>1.e-10)&(dot<.15*area)):
                raise ValueError('Fold in native collar')
            weld=float(tree.query(candidate[:len(head)][seam])[0].max()*10.)
            if weld>seal_tolerance_mm:
                raise ValueError('Different assembled collar')
        assembled.append(candidate)
        reports.append(dict(lod=level,head=len(head),vertices=len(candidate),
                            fixed=int((t==0).sum()),maximum_mm=float(residual.max()),
                            protected_mm=float(residual[:len(head)][t==0].max(initial=0.))))
    encoded=writer.encode(reader,data,assembled,moves)
    if layout_digest(reader,encoded)!=layout:
        raise ValueError('Rig weights, indices or UVs changed')
    return encoded,dict(shift_cm=delta.tolist(),lods=reports,weld_mm=weld,matched=int(seam.sum()),
                        protected_joints=int(protected.sum()),layout=layout,blend_cm=[start,end])


def replay(editor, character, plan):
    """Match the calibrated sequence, including the solver's warm start."""
    req = plan['request']
    bind = plan['solve']
    amounts = req['sample']
    if (len(amounts)!=3 or amounts[0]!=0. or bind.get('hold') or bind.get('clipped') is not False
            or not 0. < abs(amounts[1]) < abs(amounts[2]) <= 2.
            or not 0. <= bind['amount']/amounts[-1] <= 1. or amounts[1]/amounts[2] <= 0.):
        raise ValueError('Unverified body sweep')
    base = {str(c.name): c.target_measurement for c in editor.get_body_constraints(character,True)}
    targets = {k:base[k] for k in req['locks']}
    targets[STYLE] = bind['amount']
    if targets!=plan['targets']:
        raise ValueError('Starting proportions differ from the calibrated rig')
    for amount in amounts[1:]:
        controls(editor,character,base,req['locks'],amount)
    return controls(editor,character,base,req['locks'],bind['amount'])


def check_import(plan, *, meshes, reference, registered, reconstructed, fitted_body,
                 native_body, joint_spans, tolerance_mm=.005):
    """Test the actual imported head LODs, collar and preserved facial region in cm.

    The native importer regenerates auxiliaries such as lashes. Isolate the head
    surface, compare the non-collar against the old native head in the new frame
    and check the whole LOD0 head directly against the encoded result.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    proof = plan['proof']
    shift = np.asarray(proof['shift_cm'],dtype=float)[[0,2,1]]
    if (not .0001<=tolerance_mm<=.01 or shift.shape!=(3,) or not np.isfinite(shift).all()
            or np.linalg.norm(shift)>3. or len(proof['lods'])!=8 or proof['matched']!=92
            or any(len(m)!=8 for m in (meshes,reference,registered,reconstructed))):
        raise ValueError('Unverified collar plan')
    target,body = (np.asarray(m,dtype=float) for m in (fitted_body,native_body))
    if (target.shape!=(30455,3) or target.shape!=body.shape or
            not np.isfinite(body).all() or not np.array_equal(target,body)):
        raise ValueError('Native body could not reproduce its calibration')
    if not abs(joint_spans['thigh']-plan['solve']['hip_cm'])<=.01:
        raise ValueError('Wrong calibrated hip span')
    tree = cKDTree(body)
    lods = []
    end = proof['blend_cm'][1]
    def peak(x):
        return float(np.linalg.norm(x,axis=1).max(initial=0.)*10.)
    for level,spec in enumerate(proof['lods']):
        count = spec['head']
        rows = [np.asarray(c[level],dtype=float) for c in (meshes,reference,registered,reconstructed)]
        if (spec['lod']!=level or (not level and count!=24049) or not 3<=count<=spec['vertices']
                or any(a.shape!=(spec['vertices'],3) or not np.isfinite(a).all() for a in rows)):
            raise ValueError('Different head topology')
        current,source,stock,encoded = (a[:count] for a in rows)
        protected = stock[:,2]>=end
        residual = peak((current-source-shift)[protected])
        error = peak(current-encoded)
        if (int(protected.sum())!=spec['fixed'] or protected.sum()<=.6*count
                or residual>(.001 if not level else tolerance_mm)
                or not level and error>.001):
            raise ValueError('The calibrated portrait moved on import')
        if not level:
            seam = tree.query(stock)[0]*10. <= tolerance_mm
            weld = float(tree.query(current[seam])[0].max(initial=0.)*10.)
            if seam.sum()!=92 or weld>tolerance_mm:
                raise ValueError('The imported collar does not meet the body')
        lods.append(dict(level=level,head=count,protected=int(protected.sum()),
                         protected_mm=residual,import_mm=error))
    return dict(max_weld_mm=weld,matched=int(seam.sum()),lods=lods,spans=joint_spans,
                hip_error_mm=abs(joint_spans['thigh']-plan['solve']['hip_cm'])*10.,
                shift_cm=shift.tolist(),vertices=len(body))


def surface_hash(vertices, count):
    """Fingerprint a native Z-up array, shared by the readback and the live actor."""
    from array import array
    import hashlib
    if len(vertices)!=count:
        raise ValueError('Different number of native vertices')
    data = array('f',(float(value) for xyz in vertices for value in xyz))
    if len(data)!=3*count or any(not math.isfinite(value) for value in data):
        raise ValueError('Invalid native surface')
    return hashlib.sha256(data.tobytes()).hexdigest()
