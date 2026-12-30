"""Independent hand observations and phalanx controls on an existing body skeleton.

The worker never fits the same finger from a different photograph. A solution
in the palm frame does not by itself establish the wrist or the camera.
"""
from itertools import combinations
import numpy as np


DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
BASES = (1, 5, 9, 13, 17)
TIPS = (4, 8, 12, 16, 20)


def _points(data, shape):
    x = np.asarray(data, dtype=float)
    if x.shape != shape or not np.all(np.isfinite(x)):
        raise ValueError('Invalid hand measurement')
    return x


def _distance(a, b):
    return np.linalg.norm(a-b, axis=-1)


def detect(rgb, pose, detector):
    """Run a local HandLandmarker on the full frame and wrist crops in four orientations."""
    import cv2
    import mediapipe as mp
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB')
    h, w, _ = rgb.shape
    regions = [('full', rgb, np.array([w, h]), np.zeros(2))]
    body = _points(pose, (33, 3))
    for side, wrist in zip('lr', body[15:17]):
        if wrist[2] < .2 or np.any((wrist[:2] < 0) | (wrist[:2] > 1)):
            continue
        for frac in (.35, .47):
            size = 2*round(.5*max(w, h)*frac)
            origin = np.rint(wrist[:2]*[w, h]) - size/2
            matrix = np.column_stack((np.eye(2), -origin))*512/size
            crop = cv2.warpAffine(rgb, matrix, (512, 512))
            regions.append((side+str(round(100*frac)), crop, size, origin))
    observations = []
    for label, patch, extent, corner in regions:
        for i in range(4):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.rot90(patch, i)))
            hit = detector.detect(image)
            basis = np.linalg.matrix_power([[0, -1], [1, 0]], i)
            for info, screen, space in zip(hit.handedness, hit.hand_landmarks, hit.hand_world_landmarks,
                                            strict=True):
                if not info or info[0].score < .7:
                    continue
                uv = (np.array([(p.x, p.y) for p in screen])-.5) @ basis.T + .5
                xy = uv*extent + corner
                if np.any((uv < .005) | (uv > .995) | (xy < 0) | (xy >= [w, h])):
                    continue
                xyz = np.array([(p.x, p.y, p.z) for p in space])
                xyz[:, :2] = xyz[:, :2] @ basis.T
                # A selfie may be mirrored. Match the body by wrist, never by the category alone.
                observations.append(dict(crop=label, turn=i, category=info[0].category_name,
                                         confidence=info[0].score, xy=xy.tolist(), xyz=xyz.tolist()))
    return observations


def select(samples, pose, wh):
    """Choose one measured hand by repeatability. Do not mix frames or swap wrists."""
    wrists = _points(pose, (33, 3))[15:17]
    scale = _points(wh, (2,))
    if scale.min() <= 0:
        raise ValueError('Invalid photo size')
    buckets = {side: [] for side in 'lr'}
    for hit in samples:
        xy = _points(hit['xy'], (21, 2))
        xyz = _points(hit['xyz'], (21, 3))
        if (hit['turn'] not in range(4) or hit['category'] not in ('Left','Right') or
                not .7 <= hit['confidence'] <= 1 or np.any((xy < 0) | (xy >= scale))):
            continue
        distances = _distance(wrists[:, :2]*scale, xy[0])
        which = int(distances.argmin())
        radius = float(_distance(xy, xy[0]).max())
        if (wrists[which, 2] < .2 or radius < 24 or
                distances[which] > min(radius, .135*max(scale)) or
                distances[1-which] - distances[which] < .20*radius or
                not .025 < _distance(xyz[0], xyz[9]) < .16):
            continue
        buckets['lr'[which]].append((hit, xy, radius, float(distances[which])))
    answers = {}
    for side, records in buckets.items():
        options = []
        for hit, xy, radius, error in records:
            neighbors = [(item, float(_distance(xy, points).max())) for item, points, _, _ in records
                         if item['category'] == hit['category']]
            close = [(item, d) for item, d in neighbors if d < .105*radius]
            turns = {item['turn'] for item, _ in close}
            crops = {item['crop'] for item, _ in close}
            if len(turns) < 3 or len(crops) < 2:
                continue
            worst = max(d for _, d in close)
            score = (len(turns),len(crops),len(close),-worst,hit['confidence'])
            row = dict(sample=hit, turns=sorted(turns), crops=sorted(crops), repeats=len(close),
                       worst_px=worst, radius_px=radius, body_wrist_px=error,
                       wrist_supported=bool(error <= .18*radius))
            options.append((score, row))
        answers[side] = (max(options,key=lambda pair: pair[0])[1] if options else
                         dict(holds=['no repeatable full hand'], observations=len(records)))
    return answers


def _unit(v):
    n = float(np.linalg.norm(v))
    if n < 1.e-6:
        raise ValueError('Degenerate hand frame')
    return v/n


def _basis(a, b):
    x = _unit(a)
    z = _unit(np.cross(a, b))
    return np.column_stack((x, np.cross(z, x), z))


def _align(a, b):
    from scipy.spatial.transform import Rotation
    axis = np.cross(_unit(a),_unit(b))
    length = float(np.linalg.norm(axis))
    if length < 1.e-8 and a@b < 0:
        raise ValueError('Ambiguous arm swing')
    v = axis*(np.arctan2(length, _unit(a)@_unit(b))/max(length, 1.e-12))
    return Rotation.from_rotvec(v).as_matrix()


def _segments(p, q):
    # Closest pair of points on two finite straight segments, including parallel cases.
    a, b = p
    c, d = q
    def line(x, y, z):
        direction = y-x
        t = np.clip((z-x)@direction/max(direction@direction,1.e-10),0.,1.)
        return float(_distance(z,x+direction*t))
    best = min(line(a,b,c),line(a,b,d),line(c,d,a),line(c,d,b))
    mat = np.column_stack((b-a, c-d))
    st = np.linalg.lstsq(mat,c-a,rcond=None)[0]
    if np.all((st >= 0.) & (st <= 1.)):
        best = min(best, float(np.linalg.norm(mat@st+a-c)))
    return best


def _spacing(chains):
    """Digit centreline clearance in cm. Does not certify the surrounding skin."""
    return {f'{a}/{b}': min(_segments(seg, other)
                for seg in zip(chains[a],chains[a][1:]) for other in zip(chains[b],chains[b][1:]))
            for a,b in combinations(DIGITS,2)}


def fit_arm(positions, rotations, bones, camera, side, chosen):
    """Test a compatible forearm branch at the calibrated wrist ray.

    Only the forearm swing, roll, wrist and fingers can move. Lock the elbow and
    all upper-body tracks. The 5 tips remain held out, including the thumb.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    if side not in ('l','r'):
        raise ValueError('Unknown anatomical side')
    obs = chosen['sample']
    photo = _points(obs['xy'], (21,2))
    basis = _points([camera[k] for k in ('right','down','ahead')], (3,3))
    if not np.allclose(basis@basis.T, np.eye(3),atol=2.e-5):
        raise ValueError('Non-orthogonal camera basis')
    target = _points(obs['xyz'], (21,3)) @ basis
    center = _points(camera['wh'],(2,))/2
    origin = _points(camera['at'],(3,))
    f = float(camera['f'])
    if not 0 < f < 1.e6 or center.min() <= 0:
        raise ValueError('Invalid projection')

    def at(k):
        return _points(positions[k+'_'+side],(3,))
    def rot(k):
        m = _points(rotations[k+'_'+side],(3,3))
        if not np.allclose(m.T@m,np.eye(3),atol=1.e-5) or np.linalg.det(m)<0:
            raise ValueError('Invalid native rotation')
        return m
    def project(p):
        coords = (p-origin) @ basis.T
        if coords[...,2].min() <= 0:
            raise ValueError('Hand behind the camera')
        return center + f*coords[...,:2]/coords[...,2:]
    def angle(matrix):
        return float(np.degrees(Rotation.from_matrix(matrix).magnitude()))
    def quat(matrix):
        return Rotation.from_matrix(matrix).as_quat().tolist()

    shoulder, elbow, wrist = at('upperarm'), at('lowerarm'), at('hand')
    roll = rot('lowerarm')
    palm = rot('hand')
    ray = _unit(np.r_[(photo[0]-center)/f,1.] @ basis)
    radius = np.linalg.norm(wrist-elbow)
    t = ray@(elbow-origin)
    nearest = origin+ray*t
    gap = radius**2 - float(_distance(nearest,elbow))**2
    if gap < 0:
        return dict(holds=['out of forearm reach'], miss_cm=float(np.linalg.norm(nearest-elbow)-radius))
    local = {d: np.array([(at(d+'_%02d'%j)-wrist)@palm for j in (1,2,3)]) for d in DIGITS}
    axes = {d: [palm.T@rot(d+'_%02d'%j) for j in (1,2,3)] for d in DIGITS}
    # The rig has no tip bone. A constrained last segment is only an estimate,
    # never a substitute for an observed skin contact or a measured nail.
    tip = {'thumb':.78, 'index':.78, 'middle':.74, 'ring':.78, 'pinky':.90}
    lengths = np.array([_distance(local[d][1],local[d][2])*tip[d] for d in DIGITS])
    distal = [[name+'_%02d_'%j+side for j in (1,2,3)] for name in DIGITS]
    sign = (1 if side=='l' else -1)
    for chain in distal:
        if any(bones[k]['parent']!=parent or sign*bones[k]['xyz'][0]<=0
               for k,parent in zip(chain[1:],chain[:2])):
            raise ValueError('Invalid native digit chain')
    rest = np.stack([local[d] for d in DIGITS])
    digit_bases = np.stack([axes[d] for d in DIGITS])
    segments = np.concatenate((np.diff(rest,axis=1),lengths[:,None,None]*sign*digit_bases[:,2:3,:,0]),axis=1)
    reference = np.array([np.linalg.solve(digit_bases[:,j],segments[:,j,:,None])[...,0]
                          for j in range(3)]).transpose(1,0,2)
    parents = digit_bases[:, :-1].transpose(0,1,3,2) @ digit_bases[:,1:]
    bases = rest[:, 0]
    palm_basis = _basis(bases[2],bases[1]-bases[4])
    goal_basis = _basis(target[9]-target[0],target[5]-target[17])
    measured = goal_basis@palm_basis.T

    # A roll around the forearm belongs to the lower arm, not a twisting wrist.
    # Solve both ray intersections. Reject a branch that doubles the elbow back.
    rest_hand = Rotation.from_quat(bones['hand_'+side]['xyzw']).as_matrix()
    elbow_direction = _unit(elbow-shoulder)
    branches = []
    for polarity in (-1, 1):
        pivot = nearest+ray*polarity*np.sqrt(gap)
        arm = _unit(pivot-elbow)
        hinge = float(np.degrees(np.arccos(np.clip(elbow_direction@arm,-1.,1.))))
        if hinge>149.:
            continue
        moved = _align(wrist-elbow,arm)@roll
        bend = angle(moved@roll.T)
        def transforms(x):
            forearm = Rotation.from_rotvec(x[0]*arm).as_matrix()@moved
            hand = forearm@rest_hand@Rotation.from_rotvec([0.,x[1],x[2]]).as_matrix()
            return forearm,hand
        def palm_loss(x):
            _, hand = transforms(x)
            predicted = bases[1:]@hand.T + pivot
            screen = project(predicted)-photo[list(BASES[1:])]
            return np.r_[screen.ravel()/max(chosen['radius_px']*.055,3.),
                         (hand-measured).ravel()/.39,x/[1.5,.4,.8]]
        bound = np.radians([82.,26.,62.])
        solve = least_squares(palm_loss,np.zeros(3),bounds=(-bound,bound),max_nfev=100)
        if solve.success:
            branches.append((float(2*solve.cost + (bend/42.)**2),pivot,hinge,bend,solve.x,*transforms(solve.x)))
    if not branches:
        return dict(holds=['no anatomical elbow branch'])
    _, pivot, hinge, bend, angles, forearm, hand = min(branches,key=lambda row:row[0])
    # Vectorized finger chains. Preserve original offsets, lengths, axes and bind poses.
    # Flexion and splay at the MCP, flexion at the PIP, coupled DIP.
    def chains(params):
        radians = params.reshape(5,3)
        vec = np.zeros((5,3,3))
        vec[:,0,1] = radians[:,0]
        vec[:,0,2] = radians[:,1]
        vec[:,1,2] = radians[:,2]
        vec[:,2,2] = radians[:,2]*.55
        delta = Rotation.from_rotvec(vec.reshape(-1,3)).as_matrix().reshape(5,3,3,3)
        world = np.empty_like(delta)
        world[:,0] = hand@digit_bases[:,0]@delta[:,0]
        for j in (1,2):
            world[:,j] = world[:,j-1]@parents[:,j-1]@delta[:,j]
        lengths = (world@reference[...,None])[...,0]
        offsets = np.concatenate([np.zeros((5,1,3)),lengths.cumsum(axis=1)],axis=1)
        return pivot + (bases@hand.T)[:,None,:]+offsets, delta
    base = np.concatenate([rest,rest[:,2:]+segments[:,2:]],axis=1)@palm.T+wrist
    targets = photo[1:].reshape(5,4,2)
    projected = target[1:].reshape(5,4,3)
    directions = np.diff(projected,axis=1)[:,:2]
    directions /= np.maximum(np.linalg.norm(directions,axis=-1,keepdims=True),1.e-6)
    upper = np.radians([[24.,29.,17.]]+[[16.,30.,18.]]*4).ravel()
    lower = np.radians([[-24.,-29.,-36.]]+[[-16.,-51.,-65.]]*4).ravel()
    def loss(x):
        p,_ = chains(x)
        delta = np.diff(p,axis=1)[:,:2]
        rel = delta/np.linalg.norm(delta,axis=-1,keepdims=True)-directions
        # The last native bone is the DIP pivot. No fingertip trains the solution.
        err = project(p[:,1:3])-targets[:,1:3]
        return np.r_[err.ravel()/max(3.,.055*chosen['radius_px']),rel.ravel()/.54,
                     x/np.tile([.23,.56,.64],5)]
    solve = least_squares(loss,np.zeros(15),bounds=(lower,upper),max_nfev=80)
    trial, delta = chains(solve.x)
    tracks = {'lowerarm_'+side:quat(rot('upperarm').T@forearm),'hand_'+side:quat(forearm.T@hand)}
    for d,chain in enumerate(distal):
        for j,key in enumerate(chain):
            tracks[key] = quat(Rotation.from_quat(bones[key]['xyzw']).as_matrix()@delta[d,j])
    gaps = _spacing(dict(zip(DIGITS,trial)))
    before = _distance(project(base),targets)
    after = _distance(project(trial),targets)
    protected = [f'{d}_{j}' for d,group in zip(DIGITS,after-before)
                 for j,loss_px in enumerate(group,1) if loss_px>chosen['worst_px']]
    holds = []
    if not solve.success:
        holds.append('digit fit did not converge')
    if not chosen['wrist_supported']:
        holds.append('body and hand detector wrists disagree')
    if bend>66.:
        holds.append('forearm swing')
    if min(gaps.values())<.96:
        holds.append('digit spacing')
    if max(after[:,3])>.25*chosen['radius_px']:
        holds.append('held-out fingertip')
    if protected:
        holds.append('observed point regressed')
    return dict(holds=holds, protected=protected, tracks=tracks, spacing_cm=gaps, elbow_deg=hinge,
                forearm_swing_deg=bend, roll_splay_flex_deg=np.degrees(angles).tolist(),
                digit_degrees=np.degrees(solve.x).reshape(5,3).tolist(),
                wrist_px=[float(_distance(project(p),photo[0])) for p in (wrist,pivot)],
                wrist_cm=pivot.tolist(), original_px=before.tolist(), trial_px=after.tolist(),
                held_out=list(TIPS), estimated_tips=True, native_contacts_verified=False)


class HandSurface:
    """LOD0 skin contact checks. Units are centimetres and hand and body share one mesh."""
    def __init__(self, triangles, dominant_joint, side):
        if side not in ('l','r'):
            raise ValueError('Unknown anatomical side')
        f = np.asarray(triangles)
        names = list(dominant_joint)
        self.count = len(names)
        if (f.ndim!=2 or f.shape[1]!=3 or not f.size or not np.issubdtype(f.dtype,np.integer)
                or f.min()<0 or f.max()>=self.count):
            raise ValueError('Invalid native topology')
        def belongs(prefixes):
            return np.array([name.endswith('_'+side) and name.startswith(prefixes) for name in names])
        hand = belongs(tuple(name+'_' for name in DIGITS+('hand',)))
        adjacent = belongs(('lowerarm_','wrist_'))
        self.surface = np.ascontiguousarray(f[hand[f].any(axis=1)],dtype=np.int64)
        self.obstacle = np.ascontiguousarray(f[~(hand|adjacent)[f].any(axis=1)],dtype=np.int64)
        self.ids = np.unique(self.surface)
        if not len(self.surface) or not len(self.obstacle):
            raise ValueError('Missing hand or contact surface')
        self.side = side

    def _closest(self, body, samples):
        import igl
        # Use the entire non-hand surface for signs. An artificial boundary of
        # a cropped neighbourhood may otherwise act like the inside of a limb.
        d,_,_,n = igl.signed_distance(np.ascontiguousarray(samples),body,self.obstacle,
                                      igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
        if not np.all(np.isfinite(d)) or not np.all(np.isfinite(n)):
            raise ValueError('Indeterminate signed hand distance')
        return d,n

    def inspect(self, body):
        import igl.predicates
        p = np.ascontiguousarray(_points(body,(self.count,3)))
        _,pairs,_ = igl.predicates.find_intersections(p,self.surface,p,self.obstacle)
        d,_ = self._closest(p,p[self.ids])
        return dict(triangle_pairs=len(pairs),below_skin=int((d<0).sum()),
                    clearance_mm=float(10*d.min()), tested_vertices=len(d))

    def resolve(self,body,positions,rotations,bones,camera,*,margin_mm=4.,elbow='fixed'):
        """Pose refinement after a real skin readback, retaining each phalanx angle.

        Rotating the upper arm around its shoulder permits the elbow to move in
        depth. A visible elbow has a separate projection penalty. The result
        still needs to pass a new native skin and forearm readback.
        """
        from scipy.optimize import minimize
        from scipy.spatial.transform import Rotation
        if not .1<=margin_mm<=8. or elbow not in ('fixed','visible','occluded'):
            raise ValueError('Invalid contact settings')
        p=np.ascontiguousarray(_points(body,(self.count,3)))
        before=self.inspect(p)
        if not before['triangle_pairs'] and before['clearance_mm']>=margin_mm:
            return dict(original=before,tracks={},holds=[],native_contacts_verified=True)
        obscured=elbow=='occluded'
        fixed=elbow=='fixed'
        smp=p[self.ids]
        side=self.side
        upper,lower,wrist=['%s_%s'%(k,side) for k in ('upperarm','lowerarm','hand')]
        parent=bones[upper]['parent']
        S,E,W=[positions[k] for k in (upper,lower,wrist)]
        u,l,r=[rotations[k] for k in (upper,lower,wrist)]
        keys=[lower,wrist]+[k+'_03_'+side for k in DIGITS]
        original=np.array([positions[k] for k in keys])
        cam=np.array([camera[k] for k in ('right','down','ahead')])
        if not np.allclose(cam@cam.T,np.eye(3),atol=2.e-5) or not 0<camera['f']<1.e6:
            raise ValueError('Invalid native camera')
        def proj(points):
            v=(points-camera['at'])@cam.T
            if v[:,2].min()<=0:raise ValueError('Behind camera')
            return camera['f']*v[:,:2]/v[:,2:]
        target=proj(original)
        radii=np.array([150 if obscured else 5,7,9,9,9,9,9])[:,None]*max(camera['wh'])/1600.
        neutral=Rotation.from_quat(bones[wrist]['xyzw']).as_matrix()
        init=np.r_[np.zeros(6),Rotation.from_matrix(neutral.T@l.T@r).as_rotvec()]
        limits=np.deg2rad([60 if obscured else 32]*3+[52]*3+[7,26,64])
        if fixed:
            limits[:3]=0.
            limits[3:6]=np.deg2rad(34.)
            radii[1:]=np.array([13,22,22,22,22,22])[:,None]*max(camera['wh'])/1600.
        lam=np.deg2rad([21 if obscured else 9]*3+[18]*3+[5,20,28])
        if fixed:lam[3:6]=np.deg2rad(10.)
        def xf(x):
            a,b,c=Rotation.from_rotvec(x.reshape(3,3)).as_matrix()
            e=S+a@(E-S)
            w=e+b@(W-E)
            hand=b@l@neutral@c
            return e,w,hand@r.T,a@u,b@l,hand
        def move(x,V):
            e,w,rot,*_=xf(x)
            return (V-W)@rot.T+w
        def project(x):
            return proj(np.vstack((xf(x)[0],move(x,original[1:]))))
        def hinge(x):
            e,w,*_=xf(x)
            return float(_unit(e-S)@_unit(w-e))
        def objective(x):
            drift=project(x)-target
            return np.sum((drift/radii)**2)+np.sum(((x-init)/lam)**2)+((hinge(x)-hinge(init))/.28)**2
        x=init.copy()
        choices=[]
        for it in range(18):
            pts=move(x,smp)
            d,norm=self._closest(p,pts)
            if d.min()*10>=margin_mm-.012:choices.append((float(objective(x)),x.copy(),d.min()))

            ids=np.argsort(d)[:180]
            def goals(y):
                gaps=d[ids]+np.sum((move(y,smp[ids])-pts[ids])*norm[ids],axis=1)-margin_mm*.1
                return np.r_[gaps,hinge(y)+.83]
            opt=minimize(objective,x,method='SLSQP',bounds=list(zip(-limits,limits)),constraints=[dict(type='ineq',fun=goals)],options={'maxiter':55})
            if not np.all(np.isfinite(opt.x)) or np.linalg.norm(opt.x-x)<.0002:break
            x=opt.x
        if not choices:return dict(original=before,tracks={},holds=['contact unresolved'],native_contacts_verified=False)
        _,x,gap=min(choices,key=lambda a:a[0])
        e,w,rot,uu,ll,hh=xf(x)
        quat=lambda z:Rotation.from_matrix(z).as_quat().tolist()
        tracks = {lower:quat(uu.T@ll), wrist:quat(ll.T@hh)}
        if not fixed:tracks[upper]=quat(rotations[parent].T@uu)
        return dict(tracks=tracks, original=before, wrist_cm=w.tolist(), elbow=elbow,
                    delta_deg=np.degrees(x-init).tolist(), estimated_clearance_mm=float(gap*10),
                    tracked_drift_px=dict(zip(keys,_distance(project(x),target).tolist())),
                    holds=['native readback required'], native_contacts_verified=False)
