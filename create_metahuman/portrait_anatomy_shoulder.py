"""Calibrated rigid shoulder candidates for numerical contact testing.

Work in the clavicle's rest coordinate system in centimetres. Use paired
template and fitted coordinates with intact correspondences. The shoulder
blade and collarbone remain rigid during every replay. The proposal never
edits the supplied meshes or infers an active muscle attachment.
"""
if __package__:
    from . import portrait_anatomy as geometry
else:
    import portrait_anatomy as geometry


def _positive(mesh):
    import numpy as np
    x, f = np.asarray(mesh[0], dtype=float), np.asarray(mesh[1])
    geometry._check(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all()
                    and f.ndim == 2 and f.shape[1] == 3 and len(f) and f.dtype.kind in 'iu'
                    and f.min() >= 0 and f.max() < len(x), 'Invalid shoulder obstacle')
    f = np.ascontiguousarray(f, dtype=np.int64)
    if geometry._volume(x, f) < 0.:
        f = f[:, ::-1].copy()
    return x, f


def register(template, fitted, faces):
    """Fit one affine rest transformation per bone before applying rigid FK."""
    import numpy as np
    raw, target = np.asarray(template, dtype=float), np.asarray(fitted, dtype=float)
    geometry._check(raw.ndim == 2 and raw.shape == target.shape and raw.shape[1] == 3
                    and np.isfinite(raw).all() and np.isfinite(target).all(), 'Lost bone correspondence')
    source = geometry._solid((raw, faces))
    geometry._check(len(source[0]) == len(target), 'Unreferenced bone vertex')
    origin = raw - raw.mean(0)
    linear, _, rank, _ = np.linalg.lstsq(origin, target - target.mean(0), rcond=None)
    geometry._check(rank == 3 and np.linalg.det(linear) > 0., 'Reflected or collapsed bone')
    aligned = origin @ linear + target.mean(0)
    surface = geometry._solid((aligned, faces))
    shift = np.linalg.norm(aligned - target, axis=1) * 10.
    return surface, dict(matrix=linear.tolist(), shift_median_mm=float(np.median(shift)),
                         shift_max_mm=float(shift.max()), volume_cm3=float(geometry._volume(*surface)))


def _distance(mesh, x):
    import igl
    import numpy as np
    d, _, closest, _ = igl.signed_distance(x, *mesh, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
    n = (x - closest) * np.sign(d[:, None])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-9)
    return d, n


def _near(surface, points, padding):
    import numpy as np
    p, f = surface
    x = p[f]
    lo, hi = points.min(0) - padding, points.max(0) + padding
    keep = ((x.min(1) <= hi) & (x.max(1) >= lo)).all(1)
    ids, tri = np.unique(f[keep], return_inverse=True)
    geometry._check(len(ids), 'Unrelated shoulder coordinates')
    return p[ids], tri.reshape(-1, 3)


def _inside(surface, full, x, radius):
    import igl
    import numpy as np
    d, n = _distance(surface, x)
    near = abs(d) <= radius
    sign = np.ones(len(d))
    if near.any():
        sign[near] = np.where(abs(igl.fast_winding_number(*full, x[near])) > .5, 1., -1.)
    n *= np.sign(d[:, None]) * sign[:, None]
    return abs(d) * sign, n


def _align(blade, reference, joint, views, *, penalty, skin_cm, clearance_cm,
           rotation_bound, shift_bound_cm):
    """Fit a single bounded rigid transform to the supplied control poses."""
    import cv2
    import numpy as np
    from scipy.optimize import least_squares
    x, f = blade
    probes = np.vstack((x, x[f].mean(1)))
    trust = np.max(np.linalg.norm(x - reference, axis=1))
    cache = {}

    def sample(params):
        key = params.tobytes()
        if key in cache:
            return cache[key]
        rot, gradient = cv2.Rodrigues(params[:3])
        dr, shift = gradient.reshape(3, 3, 3), params[3:]
        here = (probes - joint) @ rot.T + joint + shift
        jac = np.einsum('ijk,nk->nij', dr, probes - joint)
        rows = lambda a, b: np.einsum('nij,nj->ni', a, b)
        current = here[:len(x)]
        change = current - x
        base = penalty / np.sqrt(len(x))
        disp = current - reference
        size = np.linalg.norm(disp, axis=1)
        gap = np.maximum(0., size - trust) * .75
        results = [change.ravel() * base, gap]
        rb = np.concatenate((jac[:len(x)].transpose(0, 2, 1), np.tile(np.eye(3), (len(x), 1, 1))), axis=2)
        mats = [rb.reshape(-1, 6) * base]
        unit = disp / np.maximum(size[:, None], 1.e-10)
        mats.append(np.column_stack((rows(jac[:len(x)], unit), unit)) * (gap > 0.)[:, None] * .75)
        for interior, surface, other in views:
            if interior:
                d, n = _inside(surface, other, here, 2.)
                limit = skin_cm
            else:
                d, n = _distance(surface, here)
                limit = clearance_cm
            results.append(np.minimum(0., d - limit))
            mats.append(np.column_stack((rows(jac, n), n)) * (d < limit)[:, None])
            if not interior:
                local = (other - joint - shift) @ rot + joint
                d, n = _distance(blade, local)
                extra = np.einsum('ikj,nk->nij', dr, other - joint - shift)
                results.append(np.minimum(0., d - limit))
                mats.append(np.column_stack((rows(extra, n), -n @ rot.T)) * (d < limit)[:, None])
        rec = np.concatenate(results), np.vstack(mats)
        cache.clear()
        cache[key] = rec
        return rec

    bounds = np.repeat([rotation_bound, shift_bound_cm], 3)
    fit = least_squares(lambda p: sample(p)[0], np.zeros(6), jac=lambda p: sample(p)[1],
                        bounds=(-bounds, bounds), max_nfev=40, ftol=1.e-7)
    geometry._check(fit.success and np.isfinite(fit.x).all() and not np.any(fit.active_mask),
                    'Shoulder registration failed or reached its search bounds')
    rot = cv2.Rodrigues(fit.x[:3])[0]
    moved = (x - joint) @ rot.T + joint + fit.x[3:]
    return (moved, f), dict(rotation=rot.tolist(), shift_cm=fit.x[3:].tolist(),
                            calls=int(fit.nfev), measured_cost=float(fit.cost))


def _translate(blade, skin, clearance, reach):
    """Minimum common correction across the selected body envelopes."""
    import numpy as np
    from scipy.optimize import minimize
    x, f = blade
    probes = np.vstack((x, x[f].mean(1)))
    views = [(_near(mesh, x, max(1.5, 2. * reach)), mesh) for mesh in skin]
    shift = np.zeros(3)
    for _ in range(5):
        pairs = []
        for surface, full in views:
            d, n = _inside(surface, full, probes + shift, clearance + reach)
            hit = np.flatnonzero(d < clearance + 1.e-5)
            if len(hit):
                pairs.append((n[hit], clearance - d[hit] + n[hit] @ shift))
        if not pairs:
            break
        a, b = map(np.concatenate, zip(*pairs))
        trial = minimize(lambda v: v @ v, shift, jac=lambda v: 2. * v, method='SLSQP',
                         constraints=[dict(type='ineq', fun=lambda v: a @ v - b, jac=lambda v: a)])
        geometry._check(trial.success and np.linalg.norm(trial.x) <= reach,
                        'No common shoulder translation within reach')
        move = np.linalg.norm(trial.x - shift)
        shift = trial.x
        if move < 1.e-5:
            break
    return (x + shift, f), shift.tolist()


def _cut(blade, obstacles, pitch, margin, max_samples):
    """Subtract a local motion envelope. Never voxelize the thin bone itself."""
    import igl
    from igl import predicates
    from igl.copyleft import cgal
    import numpy as np
    from skimage.measure import marching_cubes
    v, t = blade
    ids = []
    for x, f in obstacles:
        crossings = predicates.find_intersections(v, t, x, f)[1]
        if len(crossings):
            ids.extend(np.unique(t[crossings[:, 0]]))
        d2 = igl.point_mesh_squared_distance(v, x, f)[0]
        ids.extend(np.flatnonzero(d2 < (margin + 2. * pitch) ** 2))
    if not ids:
        return blade
    near = v[np.unique(ids)]
    origin, high = near.min(0) - 4. * pitch, near.max(0) + 4. * pitch
    grid = np.ceil((high - origin) / pitch)
    geometry._check(np.prod(grid) <= max_samples, 'Excessive shoulder sampling')
    rows = [np.arange(a, b, pitch) for a, b in zip(origin, high)]
    shape = tuple(map(len, rows))
    q = np.column_stack([row.ravel() for row in np.meshgrid(*rows, indexing='ij')])
    mask = np.flatnonzero(_distance(blade, q)[0] < margin + 2. * pitch)
    points = q[mask]
    values = np.full(len(points), 2. * pitch)
    for x, f in obstacles:
        lo, hi = x.min(0) - margin - pitch * 2., x.max(0) + margin + pitch * 2.
        keep = np.flatnonzero(((points >= lo) & (points <= hi)).all(1))
        if len(keep):
            d = _distance((x, f), points[keep])[0]
            values[keep] = np.minimum(values[keep], d - margin)
    field = np.full(len(q), pitch)
    field[mask] = values
    field = field.reshape(shape)
    for k in range(3):
        side = field.swapaxes(0, k)
        side[0] = side[-1] = pitch
    if field.min() >= 0.:
        return blade
    p, f, _, _ = marching_cubes(field, 0., allow_degenerate=False)
    cutter = _positive((p.astype(float) * pitch + origin, f.astype(np.int64)))
    geometry._check(geometry._closed(cutter[1]) and
                    not predicates.find_self_intersections(*cutter, True)[0], 'Invalid contact envelope')
    result, faces, _ = cgal.mesh_boolean(v, t, *cutter, 'difference')
    geometry._check(len(faces) and igl.facet_components(faces)[0] == 1 and
                    geometry._closed(faces) and not predicates.find_self_intersections(result, faces, True)[0],
                    'Cut would sever the shoulder blade or break its surface')
    ids, triangles = np.unique(faces, return_inverse=True)
    return result[ids], triangles.reshape(-1, 3)


def fit(blade, collar, *, upper_arm, muscle, skin, center_cm, controls,
        penalty, skin_target_mm, skin_support_mm, contact_target_mm,
        rotation_bound, shift_bound_mm, reach_mm, pitch_mm, muscle_allowance_mm,
        bone_allowance_mm, max_samples, target_faces, max_loss_fraction,
        shape_limit_mm):
    """Fit a blade from a template and local motion samples, preserving rigid FK.

    blade and collar contain (template, fitted, faces). Each obstacle is a
    sequence of (vertices, faces), expressed relative to the same carrier.
    Pass skin as a map from selected pose index to full skin. Use every
    distinct arm and muscle pose for the contact envelope. Callers must replay
    final reduced geometry through contact, coverage and articulation checks.
    Distances use centimetres except where the parameter specifies millimetres.
    """
    import igl
    import numpy as np
    geometry._check(len(controls) and len(upper_arm) == len(muscle) and
                    all(0 <= i < len(muscle) and i in skin for i in controls) and
                    all(0 <= i < len(muscle) for i in skin) and 0. < max_loss_fraction < 1.
                    and all(np.isfinite(v) and v > 0. for v in (
                        penalty, skin_target_mm, skin_support_mm, contact_target_mm,
                        rotation_bound, shift_bound_mm, reach_mm, pitch_mm, muscle_allowance_mm,
                        bone_allowance_mm, max_samples, target_faces, shape_limit_mm)),
                    'Invalid shoulder controls or limits')
    pivot = np.asarray(center_cm, dtype=float)
    geometry._check(pivot.shape == (3,) and np.isfinite(pivot).all(), 'Invalid shoulder pivot')
    rest, before = register(*blade)
    clavicle, anchor = register(*collar)
    x, f = rest
    arm = [_positive(mesh) for mesh in upper_arm]
    tissue = [_positive(mesh) for mesh in muscle]
    body = {i: _positive(mesh) for i, mesh in skin.items()}
    views = []
    for i in controls:
        solids = [arm[i], tissue[i]]
        if i == controls[0]:
            solids.append(clavicle)
        for mesh in solids:
            nearby = y, tri = _near(mesh, x, 2.)
            views.append((False, nearby, np.vstack((y, y[tri].mean(1)))))
        views.append((True, _near(body[i], x, 2.), body[i]))
    aligned, rigid = _align(
        rest, np.asarray(blade[1]), pivot, views, penalty=penalty,
        skin_cm=skin_target_mm / 10., clearance_cm=contact_target_mm / 10.,
        rotation_bound=rotation_bound, shift_bound_cm=shift_bound_mm / 10.)
    positioned, offset = _translate(aligned, body.values(), skin_support_mm / 10., reach_mm / 10.)
    candidate = positioned
    stages = {}
    for key, obstacles, margin in [('collar', [clavicle], bone_allowance_mm),
                                   ('humerus', arm, bone_allowance_mm),
                                   ('muscle', tissue, muscle_allowance_mm)]:
        candidate = _cut(candidate, obstacles, pitch_mm / 10., margin / 10., max_samples)
        stages[key] = geometry._volume(*candidate)
    p, t = candidate
    if len(t) > target_faces:
        p, t, _, _ = igl.decimate(np.asfortranarray(p), np.asfortranarray(t, dtype='i4'),
                                   int(target_faces), True)
    final = geometry._solid((p, t))
    volume = geometry._volume(*final)
    ratio = volume / before['volume_cm3']
    def displacement(a, b):
        probes = np.vstack((a[0], a[0][a[1]].mean(1)))
        return float(np.sqrt(igl.point_mesh_squared_distance(probes, *b)[0].max()) * 10.)
    moved = max(displacement(positioned, final), displacement(final, positioned))
    geometry._check(len(final[1]) <= target_faces, 'Shoulder surface exceeds the face budget')
    geometry._check(abs(1. - ratio) <= max_loss_fraction and moved <= shape_limit_mm,
                    'Lost shoulder volume or shape coverage')
    return final, clavicle, dict(blade=before, collar=anchor, rigid=rigid, offset_cm=offset,
                                volume_cm3=volume, volume_ratio=ratio, stages_cm3=stages,
                                max_sampled_change_mm=moved, tested_frames=len(muscle),
                                replay_required=True)
