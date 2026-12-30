"""Local portrait correctives. All inputs are arrays or JSON, all outputs are proposals.

Call refine with vertices in cm and optionally triangles, controls and views.
Each fixed view has a name, role, camera, target coordinates, optional posed
vertices and landmark indices. An index can be a vertex or a triangle with
barycentric weights. Region indices address the observations, not the mesh.
Native camera coordinates default to the 1024 square. Maker photo cameras
use photo_fit_core's native units. Set view['pixel'] in those units.

Controls map a region to {joint: dense vertex weights or {index: weight}}.
These should include propagation to unedited child joints. Otherwise a
sampled landmark correction is returned, never synthetic joint names.
Use per-view pose layers individually. A shared proposal needs two separate
real cameras. No fitted coefficient, neutral DNA or camera is written here.
"""
import numpy as np
from scipy.optimize import lsq_linear, minimize

if __package__:
    from . import photo_fit_core as photo
    from . import portrait_fit_surface as surface
else:
    import photo_fit_core as photo
    import portrait_fit_surface as surface


def _array(x, shape=None):
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all() or (shape is not None and a.shape != shape):
        raise ValueError('Invalid portrait array or dimensions')
    return a


def _indices(x, n):
    ids = np.asarray(x)
    if ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids >= n).any():
        raise ValueError('Out of range portrait indices')
    return ids


def _axes(camera):
    if isinstance(camera, dict):
        axes = _array([camera[k] for k in ('right', 'down', 'ahead')], (3, 3))
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4):
            raise ValueError('Use orthonormal camera axes')
        return axes
    return photo.rotation(_array(camera, (6,))[:3])


def project(vertices, camera):
    """Project world positions with the recorded native camera or a Maker photo camera."""
    p = _array(vertices)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('Expected Nx3 world coordinates')
    if not isinstance(camera, dict):
        return _array(photo.project(p, _array(camera, (6,))))
    c = (p - _array(camera['at'], (3,))) @ _axes(camera).T
    f = float(camera['focal'])
    if f <= 0 or np.any(c[:, 2] <= 1e-8):
        raise ValueError('Invalid focal length or landmark behind camera')
    return _array(_array(camera.get('principal', [512., 512.]), (2,)) + f*c[:, :2]/c[:, 2:])


def regions68():
    """Anatomical sides assuming unmirrored MediaPipe ordering."""
    return {'cheek.R':[0,1,2], 'jaw.R':[3,4,5], 'chin':[6,7,8,9,10],
            'jaw.L':[11,12,13], 'cheek.L':[14,15,16],
            'brow.R':[17,18,19], 'brow_inner.R':[20,21],
            'brow.L':[26,25,24], 'brow_inner.L':[22,23],
            'bridge':[27,28,29], 'tip':[30], 'nose':[31,32,33,34,35],
            'lid.R':list(range(36,42)), 'lid.L':list(range(42,48)),
            'corner.R':[48], 'corner.L':[54], 'lip':[49,50,51,52,53,55,56,57,58,59],
            'seal':list(range(60,68))}


class _View:
    def __init__(self, src, base):
        self.src, self.name, self.role = src, src['name'], src['role']
        self.camera = src['camera']
        self.vertices = _array(src.get('vertices', base), base.shape)
        self.linear = None
        self.common_frame = np.array_equal(self.vertices,base)
        if 'rest_to_pose' in src:
            transform = src['rest_to_pose']
            self.linear = _array(transform['linear'],(len(base),3,3))
            shift = _array(transform['offset'],base.shape)
            predicted = self.warp(base)+shift
            if (np.max(np.linalg.norm(predicted-self.vertices,axis=1))>1.e-4
                    or np.any(np.linalg.det(self.linear)<=1.e-6)):
                raise ValueError('Pose transform does not reproduce this head')
            self.common_frame = True
        target = self.target = _array(src['target'])
        n = len(target)
        if target.shape != (n, 2) or not n:
            raise ValueError('Provide nonempty Nx2 observations')
        ids = _indices(src.get('indices', np.arange(n)), len(base))
        if ids.ndim == 1:
            ids = ids[:, None]
        if ids.ndim != 2 or len(ids) != n:
            raise ValueError('Each observation needs a corresponding vertex or surface sample')
        weights = _array(src.get('weights', np.ones_like(ids)), ids.shape)
        if np.any(weights < 0) or not np.allclose(weights.sum(1), 1., atol=1e-6):
            raise ValueError('Invalid barycentric weights')
        self.ids, self.weights = ids, weights
        self.xy = self.evaluate(self.vertices)
        self.visible = np.asarray(src.get('visible', np.ones(n)), bool)
        if self.visible.shape != (n,):
            raise ValueError('Visibility must match the observations')
        groups = src.get('regions', regions68() if n == 68 else {})
        self.groups = {k:_indices(v, n) for k,v in groups.items() if len(v)}
        self.pixel = float(src.get('pixel', 1. if isinstance(self.camera, dict) else 1./1024))
        if not 0 < self.pixel < np.inf:
            raise ValueError('Invalid camera pixel scale')
        self.normals = _array(src.get('normals', np.zeros((n, 2))), (n, 2))
        length = np.linalg.norm(self.normals, axis=1, keepdims=True)
        self.normals = self.normals/np.where(length > 0, length, 1)
        self.noise = np.full(n, .5)
        if 'repeat' in src:
            self.noise = np.maximum(self.noise, np.linalg.norm(
                self.xy-_array(src['repeat'], target.shape),axis=1)/self.pixel)

    def evaluate(self, vertices):
        points = np.sum(vertices[self.ids]*self.weights[..., None], axis=1)
        return project(points, self.camera)

    def warp(self,delta):
        return delta if self.linear is None else np.einsum('nij,nj->ni',self.linear,delta)

    def rows(self, region):
        ids = self.groups.get(region, np.empty(0, int))
        return ids[self.visible[ids]]

    def eligible(self, region):
        if self.src.get('generated') or self.src.get('assisted') or not len(self.rows(region)):
            return False
        if self.role != 'primary' and not self.src.get('camera_checked'):
            return False
        if region.startswith(('brow.', 'cheek.', 'jaw.')):
            clear = self.src.get('hair_clear')
            if not (clear.get(region,False) if isinstance(clear,dict) else clear):
                return False
        return True

    def residual(self, xy):
        delta = (xy-self.target)/self.pixel
        along = np.sum(self.normals*delta, axis=1, keepdims=True)
        return np.where(self.normals.any(axis=1, keepdims=True), along*self.normals, delta)

    def report(self, xy):
        report = {}
        for tag, indices in self.groups.items():
            rows = self.rows(tag)
            report[tag] = dict(rows=rows.tolist(), hidden=indices[~self.visible[indices]].tolist(),
                               residual_px=self.residual(xy)[rows].tolist(),
                               noise_px=self.noise[rows].tolist(), supported=self.eligible(tag))
        return report


def _weights(control, n):
    if isinstance(control, dict):
        w = np.zeros(n)
        if control:
            ids = _indices([int(i) for i in control], n)
            w[ids] = list(control.values())
    else:
        w = _array(control, (n,))
    if not np.isfinite(w).all() or np.any((w < 0) | (w > 1)):
        raise ValueError('Invalid control weights')
    return w


def _basis(tag, views, controls):
    n = len(views[0].vertices)
    columns = {k:_weights(w,n) for k,w in controls.get(tag, {}).items()}
    named = bool(columns)
    if not named:
        # Without a skinning table this is a sparse landmark proposal, never a rig edit.
        for v in views:
            for i in np.unique(v.ids[v.rows(tag)]):
                columns[int(i)] = _weights({i:1.}, n)
    removed = []
    if tag.startswith('brow.'):
        for k,w in list(columns.items()):
            # Hidden lids still need protection. A brow control can skin either side.
            if any(w[v.ids[ids]].any() for v in views for t,ids in v.groups.items()
                   if t.startswith(('lid.', 'brow_inner.', 'iris.'))):
                removed.append(k)
                del columns[k]
    if not columns:
        return None
    return np.stack(list(columns.values()),axis=1), list(columns), named, removed


def _mesh_guard(p, delta, tri):
    if not len(tri):
        return {'tested':False}
    touching = tri[np.any(np.any(delta[tri] != 0, axis=2), axis=1)]
    if not len(touching):
        return {'tested':False}
    def mesh(v):
        a,b,c = v[touching].transpose(1,0,2)
        return np.cross(b-a,c-a), np.linalg.norm(np.vstack([b-a,c-b,a-c]),axis=1)
    normal, length = mesh(p)
    new, trial = mesh(p+delta)
    if np.any(np.sum(normal*new,axis=1) <= 0) or np.any(length < 1.e-9):
        return {'tested':True, 'blocked':'degenerate or flipped triangle'}
    strain = float(np.max(np.abs(trial/length-1)))
    guard = dict(tested=True, max_edge_strain=strain)
    if strain > .22:
        guard['blocked'] = 'edge strain'
    return guard


def _solve(tag, views, controls, triangles, seal):
    basis = _basis(tag, views, controls)
    if basis is None:
        return None, 'all tail controls also move a protected lid or inner brow'
    w, names, named, excluded = basis
    rebaked = False
    brow, corner = tag.startswith('brow.'), tag.startswith('corner.')
    if corner:
        if not seal:
            return None, 'paired lip contacts required'
        fitted = surface.preserve_seal(w, seal)
        rebaked = not np.allclose(fitted,w,rtol=0.,atol=1.e-10)
        w = fitted
        for v in views:
            if 'lip' in v.groups and np.any(np.abs(w[v.ids[v.groups['lip']]]) > 1e-8):
                return None, 'control moves protected lip'
    v = views[0]
    shared = len(views)>1
    # Native cameras are Y-down. The Maker photo convention is Y-up.
    down = _axes(v.camera)[1] * (1 if isinstance(v.camera, dict) else -1)
    axis = down if brow else -down
    if brow or corner:
        modes = w.T[:,:,None]*axis
    else:
        modes = (w.T[:,None,:,None]*np.eye(3)[None,:,None,:]).reshape(-1,len(w),3)
    design, goal, restrictions, limits = [], [], [], []
    for view in views:
        rows = view.rows(tag)
        before = view.residual(view.xy)
        if np.max(np.linalg.norm(before[rows],axis=1)-view.noise[rows]) <= 0:
            return None, 'target within repeat variation'
        moved = [view.evaluate(view.vertices+1e-4*(view.warp(m) if shared else m)) for m in modes]
        columns = [(view.residual(xy)-before)/1e-4 for xy in moved]
        design.append(np.stack(columns,axis=-1)[rows].reshape(-1,len(modes)))
        goal.append(-before[rows].ravel())
        if tag in ('throat','fold'):
            # Include the fixed chin during the solve. Scaling an unconstrained
            # fit afterwards can throw away most of the available correction.
            protected = view.rows('chin')
            if not len(protected):
                return None, 'no independent chin controls'
            jac = np.stack([(xy-view.xy)/(view.pixel*1e-4) for xy in moved],axis=-1)
            constraint = jac[protected].reshape(-1,len(modes))
            # Keep each coordinate in the original 0.20 pixel radius and
            # forbid reversing the error on any jaw or throat station.
            restrictions.extend([constraint,-constraint])
            limits.extend([np.full(len(constraint),.14)]*2)
            distance = np.linalg.norm(before,axis=1)
            unit = before/np.maximum(distance[:,None],1.e-10)
            signed = np.einsum('ij,ijk->ik',unit,jac)
            restrictions.extend([signed[view.visible],-signed[view.visible]])
            limits.extend([np.zeros(view.visible.sum()),distance[view.visible]])
            exact = constraint[np.repeat(distance[protected]<1e-8,2)]
            restrictions.extend([exact,-exact])
            limits.extend([np.zeros(len(exact))]*2)
    A, b = np.vstack(design), np.concatenate(goal)
    limit = .20 if brow else .10 if corner else .44 if tag in ('throat','fold') else .115
    # Regularize in cm. Restrict a station's leverage even on a large profile error.
    system = np.vstack((A,np.eye(len(modes))*(3 if brow else 1.1)))
    target = np.r_[np.clip(b,-5.,5.),np.zeros(len(modes))]
    if restrictions:
        C,d = np.vstack(restrictions), np.concatenate(limits)
        keep = np.linalg.norm(C,axis=1)>1.e-9
        C,d = C[keep],d[keep]
        result = minimize(lambda x:.5*np.sum((system@x-target)**2),np.zeros(len(modes)),
                          method='SLSQP',jac=lambda x:system.T@(system@x-target),
                          bounds=[(-limit,limit)]*len(modes),
                          constraints=[dict(type='ineq',fun=lambda x:d-C@x,jac=lambda x:-C)],
                          options=dict(maxiter=250,ftol=1.e-9))
    else:
        result = lsq_linear(system,target,bounds=(0 if brow or corner else -limit,limit))
    if not result.success:
        return None, 'bounded control solve failed'
    motion = result.x[:,None]*axis if brow or corner else result.x.reshape(-1,3)
    motion *= min(1.,limit/max(1e-12,float(np.max(np.linalg.norm(motion,axis=1)))))
    for scale in (1.,.75,.5,.25,.125):
        move = motion*scale
        delta = w@move
        if np.max(np.linalg.norm(delta,axis=1)) > limit+1e-8:
            continue
        evidence = {}
        for view in views:
            local = view.warp(delta) if shared else delta
            guard = _mesh_guard(view.vertices, local, triangles)
            if 'blocked' in guard:
                break
            xy = view.evaluate(view.vertices+local)
            rows = view.rows(tag)
            before, after = view.residual(view.xy), view.residual(xy)
            gain = np.linalg.norm(before,axis=1)-np.linalg.norm(after,axis=1)
            if np.any(gain[view.visible] < -1e-5) or not np.any(gain[rows] > view.noise[rows]):
                break
            if tag in ('throat','fold'):
                fixed = view.rows('chin')
                if np.any(np.linalg.norm(xy[fixed]-view.xy[fixed],axis=1) > .20*view.pixel):
                    break
            if view.role=='primary' and not np.any(view.normals[rows]):
                outside = photo.primary_corridor(xy[rows],view.xy[rows],view.target[rows])[0]
                if np.any(np.abs(outside) > .20*view.pixel):
                    break
            evidence[view.name] = dict(rows=rows.tolist(), gain_px=gain[rows].tolist(),
                                      predicted=view.report(xy), mesh=guard)
        else:
            ids = np.flatnonzero(np.any(np.abs(delta)>1e-10,axis=1))
            if not len(ids):
                break
            layer = dict(tag=tag, indices=ids.tolist(), delta_cm=delta[ids].tolist(),
                         source='skin' if named else 'landmark', excluded=excluded, evidence=evidence)
            if shared and any(view.linear is not None for view in views):
                layer['source'] = 'bind_corrective'
            elif rebaked:
                # Projected contact corrections require a vertex corrective.
                # Emitting the unmodified joint field would reopen the seal.
                layer['source'] = 'paired_contact'
            elif named:
                layer['joint_offsets'] = dict(zip(names,move.tolist()))
            return layer, None
    return None, 'no bounded movement survived every visible station and mesh guard'


def refine(request):
    """Propose reversible layers. The caller must independently verify a new native capture."""
    base = _array(request['vertices'])
    if base.ndim != 2 or base.shape[1] != 3:
        raise ValueError('Expected Nx3 vertices in cm')
    tri = _indices(request['triangles'],len(base)) if len(request.get('triangles', [])) else np.empty((0,3),int)
    if tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError('Expected triangular faces')
    views = [_View(v,base) for v in request['views']]
    if len(set(v.name for v in views)) != len(views) or not views:
        raise ValueError('Supply unique view names')
    checks = surface.check_views(request['views'])
    controls = request.get('controls', {})
    poses, shared, held = {}, {}, {}
    tags = sorted(set().union(*(v.groups for v in views)))
    for tag in tags:
        if tag in ('throat','fold') or tag.startswith(('brow.','corner.')):
            for v in views:
                if tag not in v.groups:
                    continue
                key = v.name+'/'+tag
                if not v.eligible(tag) or (tag=='throat' and v.role!='profile') or (tag=='fold' and v.role!='oblique'):
                    held[key] = 'unregistered, hidden or unsupported view'
                    continue
                layer, reason = _solve(tag,[v],v.src.get('controls',controls),tri,
                                       v.src.get('seal',request.get('seal')))
                if layer is None:
                    held[key] = reason
                else:
                    poses.setdefault(v.name,{})[tag] = layer
        elif tag in ('bridge','nose','tip','chin','jaw.L','jaw.R','cheek.L','cheek.R'):
            source = [v for v in views if v.eligible(tag)]
            if len(source)!=len(views) or len({v.src.get('source',v.name) for v in source})<2:
                held[tag] = 'two independent clear views and every applicable angle required'
                continue
            if not all(v.common_frame for v in source):
                held[tag] = 'shared shape requires common coordinates, not unmatched posed frames'
                continue
            if not surface.shape_ready(tag, checks):
                held[tag] = 'missing or conflicting motion, pitch, clay or feature checks'
                continue
            layer, reason = _solve(tag,source,controls,tri,None)
            if layer is None:
                held[tag] = reason
            else:
                shared[tag] = layer
    candidate = dict(poses=poses, shared=shared, surface=surface.propose(request))
    return dict(candidate=candidate, held=held, views={v.name:v.report(v.xy) for v in views},
                checks=checks, status='candidate' if any(candidate.values()) else 'hold', applied=False)
