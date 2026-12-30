"""Paired measurements and reversible colour, contact and guide fields for portrait_fit."""
import numpy as np


def _finite(values):
    value = np.asarray(values,float)
    if not np.isfinite(value).all():
        raise ValueError('Non-finite portrait observation')
    return value


def _smooth(x):
    t = np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def preserve_seal(weights, seal):
    """Match both lip banks at each contact. A pair may use vertex or triangle samples."""
    ids = np.asarray(seal['pairs'])
    if ids.ndim == 2:
        ids = ids[:,:,None]
    if (ids.ndim != 3 or ids.shape[1]!=2 or not len(ids) or ids.dtype.kind not in 'iu'
            or np.any(ids<0) or np.any(ids>=len(weights))):
        raise ValueError('Invalid lip contacts')
    bary = _finite(seal.get('weights',np.ones_like(ids)))
    if bary.shape!=ids.shape or (bary<0).any() or not np.allclose(bary.sum(2),1.):
        raise ValueError('Invalid paired contact weights')
    # Solve only on the already selected region. Never expand into the central lip.
    active = np.flatnonzero(np.any(weights!=0,axis=1))
    inverse = np.full(len(weights),-1)
    inverse[active] = np.arange(len(active))
    column = inverse[ids]
    index = np.broadcast_to(np.arange(len(ids))[:,None,None],ids.shape)
    matrix = np.zeros((len(ids),len(active)))
    ok = column>=0
    np.add.at(matrix,(index[ok],column[ok]),(bary*np.array([1.,-1.])[None,:,None])[ok])
    projected = weights.copy()
    projected[active] -= np.linalg.lstsq(matrix,matrix@weights[active],rcond=1e-10)[0]
    if np.max(np.abs(matrix@projected[active]),initial=0)>1e-8:
        raise ValueError('Lip contacts could not be preserved')
    return projected


def profile_offsets(vertices, triangles, camera, width, controls, current, stations, *,
                    limits=None, step_cm=.25, edge_limit=.22, guard_px=.18, fixed_vertices=()):
    """Reallocate the remaining translation budget on an already posed throat.

    vertices are evaluated world positions including current offsets in cm.
    Each station names an actual projected edge and interpolation fraction
    along that edge. Its signed error is measured along a fixed unit ray.
    An unmarked station is protected. The result is a replacement map, never
    additive. The caller must retrace the visible contour after this solve.
    """
    from scipy.optimize import minimize
    if __package__:
        from .portrait_fit import project, _mesh_guard, _indices
    else:
        from portrait_fit import project, _mesh_guard, _indices
    names = list(controls)
    if not names or set(current)-set(names) or set(limits or {})-set(names):
        raise ValueError('The current offsets and all budgets must belong to this skin')
    if not (0<step_cm<=.45 and 0<edge_limit<=.22 and 0<guard_px<=.20 and 0<width):
        raise ValueError('Invalid local profile limits')
    xyz = _finite(vertices)
    tri = _indices(triangles,len(xyz))
    w = _finite([controls[k] for k in names]).T
    start = _finite([current.get(k,[0.,0.,0.]) for k in names])
    caps = _finite([(limits or {}).get(k,.45) for k in names])
    if (xyz.shape!=(len(xyz),3) or tri.shape!=(len(tri),3) or w.shape!=(len(xyz),len(names))
            or start.shape!=(len(names),3) or np.any(w<0) or np.any(w.sum(1)>1.00001)
            or np.any((caps<=0)|(caps>.45)) or np.any(np.linalg.norm(start,axis=1)>caps)):
        raise ValueError('Invalid or over-budget profile controls')
    fixed = np.zeros(len(names),bool)
    if len(fixed_vertices):
        fixed = np.any(w[_indices(fixed_vertices,len(xyz))]>0,axis=0)
    neutral = xyz-w@start
    xy = project(xyz,camera)*width/1024.
    axes = np.array([camera[k] for k in ('right','down','ahead')])
    x,y,z = ((xyz-camera['at'])@axes.T).T
    gains,guards,goal = [],[],[]
    for row in stations:
        i,j = _indices(row['edge'],len(xyz))
        f = float(row['fraction'])
        normal = _finite(row['ray'])
        err = float(row['error_px'])
        if (normal.shape!=(2,) or not np.isclose(np.linalg.norm(normal),1.)
                or not np.isfinite(err) or not 0<=f<=1):
            raise ValueError('Invalid visible edge station')
        # A silhouette slides along its tangent. Project the velocity of both
        # endpoints through the perspective camera before interpolating.
        tangent = xy[j]-xy[i]
        perp = np.array([tangent[1],-tangent[0]])
        if abs(perp@normal)<=.1*np.linalg.norm(tangent):
            return dict(status='hold',reason='ambiguous grazing contour')
        derivative = np.zeros_like(start)
        for index,factor in ((i,1.-f),(j,f)):
            J = np.array([[1.,0.,-x[index]/z[index]],[0.,1.,-y[index]/z[index]]])@axes
            scale = factor*camera['focal']*width/(1024.*z[index]*(perp@normal))
            derivative += np.outer(w[index],scale*(perp@J))
        if row.get('target'):
            gains.append(-np.sign(err)*derivative.ravel())
            goal.append(min(5.,abs(err)))
        else:
            guards.append(derivative.ravel())
    if not guards or not gains:
        return dict(status='hold',reason='both target and guard stations required')
    A,B = np.asarray(gains),np.asarray(guards)
    goal = np.asarray(goal)
    # This is an upper bound before the chin, neighbours and strain vetoes.
    rows = A.reshape(len(A),len(names),3)
    headroom = np.minimum(np.linalg.norm(rows,axis=2)*step_cm,
                        np.linalg.norm(rows,axis=2)*caps-(rows*start).sum(2))[:,~fixed].sum(1)
    if np.min(headroom)<=1.e-6:
        return dict(status='hold',reason='at least one station exhausted its controls',
                    headroom_px=headroom.tolist())
    edges = np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    length = np.linalg.norm(neutral[edges[:,1]]-neutral[edges[:,0]],axis=1)
    active = np.any(w[edges[:,1]]!=w[edges[:,0]],axis=1)&(length>1e-7)
    D = (w[edges[active,1]]-w[edges[active,0]])/length[active,None]
    # Maximize the weakest station subject to all absolute and incremental
    # budgets. A strong near-chin response cannot buy a loss lower down.
    n = len(names)
    system = np.vstack([np.c_[A,-np.ones(len(A))],np.c_[-A,np.zeros(len(A))],
                        np.c_[B,np.zeros(len(B))],np.c_[-B,np.zeros(len(B))]])
    rhs = np.r_[np.zeros(len(A)),-goal,np.full(2*len(B),-guard_px)]
    def objective(x):
        return float(.5*np.sum((A@x[:-1]-goal)**2)+.55*x[:-1]@x[:-1]-4.*x[-1])
    def gradient(x):
        return np.r_[A.T@(A@x[:-1]-goal)+1.1*x[:-1],-4.]
    x = np.zeros(3*n+1)
    binding = np.empty(0,int)
    for _ in range(10):
        R = np.vstack([np.eye(n)/caps[:,None],np.eye(n)/step_cm,D[binding]/edge_limit])
        initial = R@start
        initial[n:2*n] = 0.
        def pressure(x):
            return initial+R@x[:-1].reshape(n,3)
        def slack(x):
            return 1.-np.sum(pressure(x)**2,axis=1)
        def jac(x):
            return np.c_[(-2.*R[:,:,None]*pressure(x)[:,None,:]).reshape(len(R),-1),np.zeros(len(R))]
        bounds = [(0.,0.) if lock else (-step_cm,step_cm) for lock in np.repeat(fixed,3)]
        solved = minimize(objective,x,jac=gradient,method='SLSQP',
            bounds=bounds+[(0.,float(goal.min()))],
            constraints=[dict(type='ineq',fun=lambda x:system@x-rhs,jac=lambda x:system),
                         dict(type='ineq',fun=slack,jac=jac)],
            options=dict(maxiter=240,ftol=1.e-8))
        x = solved.x
        if not solved.success or np.min(slack(x)) < -1e-6 or np.min(system@x-rhs)<-1e-6:
            return dict(status='hold',reason='no feasible profile budget',headroom_px=headroom.tolist())
        final = start+x[:-1].reshape(n,3)
        strain = np.linalg.norm(D@final,axis=1)
        violated = np.flatnonzero(strain>edge_limit+1.e-7)
        if not len(violated):
            break
        binding = np.union1d(binding,violated[np.argsort(strain[violated])[-24:]])
    else:
        return dict(status='hold',reason='local strain limit did not converge')
    # Retain exact compliance after the transport format's rounding.
    final *= np.minimum(1.,np.maximum(caps-1.e-8,0.)/
                        np.maximum(np.linalg.norm(final,axis=1),1.e-10))[:,None]
    final = start+(final-start)*np.minimum(1.,step_cm/
                        np.maximum(np.linalg.norm(final-start,axis=1),1.e-10))[:,None]
    final[fixed] = start[fixed]
    motion = w@final
    guard = _mesh_guard(neutral,motion,tri)
    if guard.get('blocked') or not guard['tested'] or x[-1]<=1.e-6:
        return dict(status='hold',reason='mesh or station guard',mesh=guard)
    touched = tri[np.any(np.any(motion[tri]!=0.,axis=2),axis=1)]
    def normals(points):
        a,b,c = points[touched].transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        return normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-12)
    guard['min_normal_cosine'] = float(np.min(
        (normals(neutral)*normals(neutral+motion)).sum(1)))
    if guard['min_normal_cosine']<=.92 or guard['max_edge_strain']>edge_limit:
        return dict(status='hold',reason='surface distortion',mesh=guard)
    return dict(status='projected',joint_offsets=dict(zip(names,final.tolist())),
                headroom_px=headroom.tolist(),gain_px=(A@(final-start).ravel()).tolist(),
                protected_shift_px=(B@(final-start).ravel()).tolist(),mesh=guard,
                frozen=[k for k,locked in zip(names,fixed) if locked],
                maximum_cm=float(np.linalg.norm(final,axis=1).max()),
                maximum_step_cm=float(np.linalg.norm(final-start,axis=1).max()))


def measure(row):
    """Compare every station in its original units. Identical captures are not repeats."""
    if not row.get('visible',True):
        return dict(status='unobserved')
    keys = ('reference','control','repeat','candidate','again')
    if not all(k in row for k in keys):
        return dict(status='incomplete')
    target,a,b,c,d = _finite([row[k] for k in keys])
    floor = float(row.get('floor',0.))
    if not np.isfinite(floor) or floor<0:
        raise ValueError('Invalid measurement precision')
    noise = np.maximum(np.maximum(np.abs(a-b),np.abs(c-d)),floor)
    # Both repeats must beat the best baseline beyond repeat noise.
    gain = np.minimum(abs(a-target),abs(b-target))-np.maximum(abs(c-target),abs(d-target))
    good = gain>noise
    worse = gain < -noise
    controlled = row.get('protect',False)
    status = ('regressed' if np.any(worse) else
              'improved' if np.all(good) else 'protected' if controlled else 'unresolved')
    return dict(status=status, gain=gain.tolist(), repeat_noise=noise.tolist(),
                passed=good.tolist(), regressed=worse.tolist())


def image_evidence(reference, control, repeat):
    """Keep aperture, brow, gaze, colour and silhouette evidence independent.

    All coordinates must be independently measured, already in the same fixed
    gate. A landmark prediction of the iris centre cannot substitute for an
    image-resolved pupil. Inputs are observations, never a shared shape prior.
    """
    records = (reference,control,repeat)
    points = _finite([r['points'] for r in records])
    if points.ndim!=3 or points.shape[1]<468 or points.shape[2]!=2:
        raise ValueError('Expected registered face landmarks for each frame')
    def compare(triple):
        if any(value is None for value in triple):
            return dict(observed=False,missing=[k for k,q in zip(('reference','control','repeat'),triple)
                                                 if q is None])
        target,a,b = _finite(triple)
        err,other = a-target,b-target
        noise = abs(a-b)
        sustained = (err*other>0)&(np.minimum(abs(err),abs(other))>noise)
        return dict(observed=True,reference=target.tolist(),control=a.tolist(),repeat=b.tolist(),
                    error=err.tolist(),repeat_error=other.tolist(),noise=noise.tolist(),
                    persistent=sustained.tolist())
    output = {}
    for side,outer,inner,upper,lower in (
            ('R',33,133,[160,159,158],[144,145,153]),
            ('L',263,362,[387,386,385],[373,374,380])):
        eye = output[side] = {}
        chord = points[:,inner]-points[:,outer]
        width = np.linalg.norm(chord,axis=1)
        if np.min(width)<=1.e-6:
            eye['aperture'] = dict(observed=False,reason='missing canthus span')
        else:
            # Distinct temporal, central, nasal gap/width ratios. Roll invariant.
            down = chord[:,::-1]*[-1.,1.]*np.sign(chord[:,0,None])
            aperture = np.sum((points[:,lower]-points[:,upper])*down[:,None,:],axis=2)/width[:,None]**2
            eye['aperture'] = compare([a if r.get('lid_visible',{}).get(side,False) else None
                                       for a,r in zip(aperture,records)])
        pupils = [r.get('pupil',{}).get(side) for r in records]
        eye['pupil_px'] = compare([p.get('gate') if p and p.get('resolved') else None for p in pupils])
        eye['iris_depth'] = compare([r.get('iris',{}).get(side,{}).get('depth') for r in records])
        eye['arch'] = {}
        for section in ('inner','crest','outer'):
            eye['arch'][section] = compare([r.get('brow',{}).get(side,{}).get(section,{}).get('height')
                                            for r in records])
    zones = ('nose','underEyeL','underEyeR','cheekL','cheekR','upperLip','lowerLip')
    output['display_rgb'] = {name:compare([r.get('patches',{}).get(name,{}).get('rgb') for r in records])
                             for name in zones}
    return output


def gaze_trial(evidence, raw, projected, parent, *, precision=None):
    """Propose one native gaze control at a time from the actual rig response.

    projected(raw) returns the two skinned pupil centres and the fitted lid
    points in the fixed camera. parent is the source rig at the measured pose.
    Never transfer gaze from a different photograph or average across eyes.
    """
    current = projected(raw)
    trials = {}
    for side in 'RL':
        pupil = evidence[side]['pupil_px']
        if not pupil['observed'] or not evidence[side]['aperture']['observed']:
            trials[side] = dict(status='hold',reason='missing pupil or aperture')
            continue
        x0 = _finite(current[side])
        errors = _finite([pupil['error'],pupil['repeat_error']])+x0-_finite(parent[side])
        floor = np.maximum(_finite(pupil['noise']),max(.5,float((precision or {}).get(side,0.))))
        guarded = _finite(current['lids'])
        other = 'L' if side=='R' else 'R'
        output = trials[side] = dict(status='hold',predicted_error=errors.tolist(),
                                      floor_px=floor.tolist(),axes={})
        for axis,pair in enumerate((('Left','Right'),('Down','Up'))):
            before = errors[:,axis]
            margin = float(floor[axis])
            if before.prod()<=0 or np.min(abs(before))<=margin:
                continue
            channels = ['eyeLook'+k+side for k in pair]
            active = [k for k in channels if raw.get(k,0.)>0.]
            if len(active)>1:
                continue
            for key in active or channels:
                base = float(raw.get(key,0.))
                if not 0<=base<=1:
                    raise ValueError('Invalid native eye channel')
                step = .02 if base<.98 else -.02
                probe = projected({**raw,key:base+step})
                slope = float((_finite(probe[side])[axis]-x0[axis])/step)
                if abs(slope)<1.e-5:
                    continue
                # The smaller repeat residual bounds the move to avoid crossing.
                desired = -np.sign(before[0])*np.min(abs(before))/slope
                value = float(np.clip(base+np.clip(desired,-.05,.05),0.,1.))
                if abs(value-base)<1.e-6:
                    continue
                after = projected({**raw,key:value})
                diff = _finite(after[side])-x0
                opposite = float(np.linalg.norm(_finite(after[other])-current[other]))
                lid = float(np.max(np.linalg.norm(_finite(after['lids'])-guarded,axis=1)))
                gains = abs(errors)-abs(errors+diff)
                if (np.min(gains[:,axis])<=margin or np.min(gains[:,1-axis])<-.20
                        or opposite>.20 or lid>.20):
                    continue
                output['axes'][key] = dict(value=value,original=base,delta_px=diff.tolist(),
                    gain_px=gains[:,axis].tolist(),other_eye_px=opposite,max_lid_px=lid)
                output['status'] = 'trial_only'
                break
    return trials


def check_views(views):
    """A check is usable only with four unique receipts in the same capture conditions.

    Each capture has id, camera, light, pose and quality values. Per-view tests
    take the fields in measure(). Name separate angles and individual sides.
    """
    report = {}
    for view in views:
        shots = view.get('captures',[])
        keys = ('camera','light','pose','quality')
        locked = (len(shots)==4 and all(s.get('id') for s in shots)
                  and len({s['id'] for s in shots})==4
                  and all(k in shots[0] and shots[0][k] is not None and
                          all(s.get(k)==shots[0][k] for s in shots) for k in keys)
                  and shots[0]['camera']==view['camera'])
        tests = {name:measure(q) for name,q in view.get('tests',{}).items()}
        report[view['name']] = dict(role=view['role'],locked=bool(locked),tests=tests)
    return report


def bridge_windows(views, steps_mm):
    """Bound a vertical bridge-root move with a fixed tip in registered views.

    A positive step lowers the root and shortens the nose. Each observation
    bounds the full detector-window length error in pixels, render minus
    reference. The allowed open interval must improve *every* repeat. This
    directional test never replaces the post-render checks in shape_ready.
    """
    steps = _finite(steps_mm)
    if not views or steps.ndim!=1 or not len(steps) or len(np.unique(steps))!=len(steps):
        raise ValueError('Provide cameras and distinct bridge steps')
    lower,upper = -np.inf,np.inf
    trials = {str(float(mm)):{} for mm in steps}
    for key,view in views.items():
        bounds = _finite(view['length_error_px'])
        scale = float(view['px_per_mm'])
        if (not np.isfinite(scale) or scale<=0 or bounds.ndim!=2 or not len(bounds)
                or bounds.shape[1]!=2 or np.any(bounds[:,0]>bounds[:,1])):
            raise ValueError('Invalid registered window bounds')
        # |e - s*x| < |e| iff x is strictly between 0 and 2*e/s.
        lower = max(lower,min(0.,2*float(bounds.max())/scale))
        upper = min(upper,max(0.,2*float(bounds.min())/scale))
        for mm in steps:
            # The signed gain is monotone over each interval for a fixed step.
            gain = np.abs(bounds)-np.abs(bounds-scale*mm)
            trials[str(float(mm))][key] = gain.min(1).tolist()
    return dict(interval_mm=[lower,upper] if lower<upper else None,
                supported_mm=[float(mm) for mm in steps if lower<mm<upper],
                worst_per_repeat_px=trials)


def shape_ready(tag, checks):
    """A pitch sweep and clay control precede chin or nasal edits. No view voting."""
    required = {'pitch','clay'} if tag in ('bridge','nose','tip','chin') else set()
    if tag in ('bridge','nose','tip'):
        required.update(('alar.L','alar.R','lower_nose','iris.L','iris.R','lid.L','lid.R'))
        if not any(row['role']=='shoulder' for row in checks.values()):
            return False
    if tag=='bridge':
        required.update(('bridge_windows','tip_width'))
    for row in checks.values():
        tests = row['tests']
        if not row['locked'] or not required.issubset(tests):
            return False
        if not tests or any(t['status'] not in ('improved','protected') for t in tests.values()):
            return False
    return True


def lock_colour(groom):
    """Fade a linear RGB correction down each curved strand, retaining all protected roots.

    upper, middle and lower are projected segment hit masks, including both
    endpoints. Each colour sample is a matched, visible sRGB triple in [0,1].
    """
    points = _finite(groom['points'])
    if points.ndim!=3 or points.shape[2]!=3:
        raise ValueError('Expected strands x points x 3')
    upper,mid,lower = [np.asarray(groom[k],bool) for k in ('upper','middle','lower')]
    if not all(m.shape==points.shape[:2] and m.any() for m in (upper,mid,lower)):
        raise ValueError('Unresolved groom strips')
    hits = mid|lower
    selected = hits.any(axis=1)
    # Physical arc length handles locks that turn upwards at the ends.
    length = np.linalg.norm(np.diff(points,axis=1),axis=2)
    arc = np.c_[np.zeros(len(points)),np.cumsum(length,axis=1)]
    start = np.where(upper,arc,0.).max(1)
    stop = np.where(hits,arc,np.inf).min(1)
    if np.any(stop[selected]<=start[selected]):
        raise ValueError('Groom transition touches a root or a protected strip')
    weight = _smooth((arc-start[:,None])/(stop-start)[:,None])
    if weight[:,0].any() or weight[upper].any() or not np.allclose(weight[hits],1.):
        raise ValueError('Unprotected upper lock')
    values = _finite([[s[k] for k in ('reference','control','repeat')] for s in groom['samples']])
    if values.ndim!=3 or values.shape[1:]!=(3,3) or np.any((values<0)|(values>1)):
        raise ValueError('Use calibrated sRGB colour triples from paired strips')
    if {s.get('strip') for s in groom['samples']} != {'middle','lower'}:
        raise ValueError('Provide both lower strips')
    linear = np.where(values<.04045,values/12.92,((values+.055)/1.055)**2.4)
    baseline = linear[:,1:]
    ratio = linear[:,:1]/np.maximum(.0001,baseline)
    if np.any(linear[:,0]-baseline.max(axis=1)<=np.abs(baseline[:,0]-baseline[:,1])):
        raise ValueError('Lower strips disagree or colour change falls within repeat noise')
    gain = np.clip(ratio.min(axis=(0,1))-1.,0.,1.)
    return dict(linear_gain=gain.tolist(),weight=weight.tolist(),changed_strands=int(selected.sum()))


def move_guides(groom, camera):
    """Fit visible guide tips, freezing the roots and any earlier protected samples."""
    if __package__:
        from .portrait_fit import project, _axes
    else:
        from portrait_fit import project, _axes
    points = _finite(groom['points'])
    targets = _finite(groom['target'])
    if points.ndim!=3 or points.shape[2]!=3 or targets.shape!=(len(points),2):
        raise ValueError('Provide one matched tip for each guide')
    fixed = np.asarray(groom['protected'],bool)
    if fixed.shape!=points.shape[:2] or np.any(fixed[:,-1]):
        raise ValueError('Tip is protected or tip assignment is ambiguous')
    tips = points[:,-1]
    error = targets-project(tips,camera)
    axes = _axes(camera)
    if isinstance(camera,dict):
        scale = ((tips-camera['at'])@axes[2])/camera['focal']
    else:
        scale = np.full(len(tips),np.exp(-camera[3]))
    step = (error@axes[:2])*scale[:,None]
    cap = float(groom.get('limit_cm',.20))
    if not 0<cap<=.4:
        raise ValueError('Groom motion outside local range')
    step *= np.minimum(1.,cap/np.maximum(np.linalg.norm(step,axis=1),1e-10))[:,None]
    p = np.arange(points.shape[1])
    start = np.where(fixed,p,0).max(1,keepdims=True)
    mask = _smooth((p-start)/(p[-1]-start))
    delta = mask[:,:,None]*step[:,None]
    residual = targets-project(tips+step,camera)
    return dict(delta_cm=delta.tolist(),before=error.tolist(),after=residual.tolist())


def separate_maps(maps):
    """Use registered *linear* UV layers. Never bake an image-space highlight into albedo."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    skin,painted,specular = _finite([maps[k] for k in ('neutral','painted','lit')])
    mask = np.asarray(maps['mark'],bool)
    if skin.ndim!=3 or skin.shape[2]!=3 or mask.shape!=skin.shape[:2] or not mask.any():
        raise ValueError('Expected a nonempty mark on registered RGB UV layers')
    distance = distance_transform_edt(~mask)
    radius = float(maps['radius'])
    if not radius>=2 or not np.isfinite(radius):
        raise ValueError('Need a resolved halo radius')
    ring = (distance>=1.15*radius)&(distance<=2*radius)
    if ring.sum()<16:
        raise ValueError('Insufficient surrounding clean skin')
    y,x = np.indices(mask.shape)
    basis = np.stack((x,y,np.ones_like(x)),axis=2)
    fit,_,rank,_ = np.linalg.lstsq(basis[ring],skin[ring],rcond=None)
    if rank<3:
        raise ValueError('Insufficient skin gradient span')
    # Correct low frequencies only. Preserve the mark, pores and all other skin.
    low = gaussian_filter(skin,(1.,1.,0.))
    excess = low-basis@fit
    luma = excess@np.array([.2126,.7152,.0722])
    gain = _smooth((radius-distance)/(.5*radius))*~mask
    gain *= luma>np.percentile(np.abs(luma[ring]),95)
    delta = -np.maximum(0.,excess)*gain[...,None]
    return dict(neutral_delta=delta.tolist(),cosmetic=(painted-skin).tolist(),
                highlights=(specular-painted).tolist(),changed_texels=int(np.count_nonzero(gain)))


def panel(sample):
    """Estimate a bracketed panel setting from single-light controls, per camera."""
    target,a,b,c,d = _finite([sample[k] for k in ('reference','control','repeat','panel','panel_repeat')])
    delta = np.stack([c-a,d-b])
    noise = np.maximum(abs(b-a),abs(d-c))
    if np.any(abs(delta)<=noise) or np.any(np.sign(delta)!=np.sign(np.stack([target-a,target-b]))):
        raise ValueError('Isolated panel did not help every alar station')
    amount = float(np.min(np.stack([target-a,target-b])/delta))
    power = float(sample['trial_power'])
    if not 0<power<np.inf:
        raise ValueError('Invalid panel power')
    return dict(power=power*min(1.,amount), trial_power=power)


def eyes(sample):
    """Keep glint, lid aperture and iris colour separate, including mirrored photos."""
    if __package__:
        from .photo_eye_core import compare_iris_observations
    else:
        from photo_eye_core import compare_iris_observations
    review = compare_iris_observations(sample['reference'],sample['control'])
    for side,eye in review['eyes'].items():
        ratio = eye.get('candidate_to_reference_luminance')
        if eye.get('status')=='compared' and ratio is not None and ratio>0:
            eye['trial_iris_gain'] = float(np.clip(1./ratio,.75,1.35))
            glint = sample.get('glint',{}).get(side)
            if glint and glint.get('count')==1:
                position = _finite(glint['offset_iris_radii'])
                if position.shape!=(2,) or np.linalg.norm(position)>1.:
                    raise ValueError('Glint outside visible iris')
                eye['glint_target'] = position.tolist()
    return review


def propose(request):
    output = {}
    for item in request['views']:
        fields = {}
        for tag,fn in [('eyes',eyes),('guides',lambda data:move_guides(data,item['camera'])),
                       ('panel',panel)]:
            if tag in item and not item.get('generated') and not item.get('assisted'):
                fields[tag] = fn(item[tag])
        if fields:
            output[item['name']] = fields
    if 'locks' in request:
        output['locks'] = lock_colour(request['locks'])
    if 'maps' in request:
        output['maps'] = separate_maps(request['maps'])
    return output
