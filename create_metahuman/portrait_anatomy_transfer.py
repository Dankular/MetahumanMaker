"""Transfer a hip registration to neighboring solids and tissue in rest space.

The original joint-only candidate and this shared-field candidate are separate
measurements. The caller must rerun the articulated contact and exterior tests
on the returned arrays. This worker does not overwrite geometry or skin weights.
"""
if __package__:
    from . import portrait_anatomy_articulation as hip
else:
    import portrait_anatomy_articulation as hip


def _normals(points, faces):
    import numpy as np
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _repair(vertices, proposed, faces, area_limit, min_cos):
    """Project only out-of-bounds vertices with SciPy's constrained optimizer.

    Smooth fields sampled on thin triangles can still reverse their normals.
    Preserve the edges of each affected one-ring. Check the original bounds on
    every triangle, including those outside the projection. No remeshing.
    """
    import numpy as np
    import igl
    from scipy.optimize import minimize
    from scipy.sparse.csgraph import connected_components
    check = hip.anatomy._check
    old = _normals(vertices, faces)
    lengths = np.linalg.norm(old, axis=1)
    check(np.min(lengths) > 1.e-10, 'Degenerate source triangle')
    unit = old / lengths[:, None]

    def measures(points):
        normals = _normals(points, faces)
        size = np.linalg.norm(normals, axis=1)
        check(np.min(size) > 1.e-10, 'Collapsed transfer triangle')
        ratio = size / lengths
        cosine = np.sum(normals * unit, axis=1) / size
        return (abs(ratio - 1.) > area_limit) | (cosine <= min_cos), ratio, cosine

    changed = proposed.copy()
    bad = measures(proposed)[0]
    active = np.unique(faces[bad])
    groups = 0
    if len(active):
        rows = np.flatnonzero(np.isin(faces, active).any(axis=1))
        ids, tri = np.unique(faces[rows], return_inverse=True)
        graph = igl.adjacency_matrix(tri.reshape(-1, 3))
        groups, components = connected_components(graph, directed=False)
        lookup = np.zeros(len(proposed), dtype=np.int64)
        for label in range(groups):
            group = ids[components == label]
            free = np.intersect1d(group, active)
            affected = rows[np.isin(faces[rows], free).any(axis=1)]
            lookup[group] = np.arange(len(group))
            local = lookup[faces[affected]]
            target = lookup[free]
            reference = proposed[group]
            d, n = lengths[affected], unit[affected]
            # Keep 5% of the allowed change in reserve for finite precision.
            area = .95 * area_limit
            cosine = 1. - .95 * (1. - min_cos)

            def constraints(delta):
                points = reference.copy()
                points[target] += delta.reshape(-1, 3)
                normals = _normals(points, local)
                size = np.linalg.norm(normals, axis=1)
                return np.r_[size - (1. - area) * d, (1. + area) * d - size,
                             np.sum(normals * n, axis=1) - cosine * size]

            result = minimize(lambda x: x @ x, np.zeros(3 * len(free)),
                              jac=lambda x: 2. * x, method='SLSQP',
                              constraints=[dict(type='ineq', fun=constraints)],
                              options=dict(ftol=1.e-10))
            check(result.success and np.isfinite(result.x).all(), 'Unresolved local tissue distortion')
            changed[free] += result.x.reshape(-1, 3)
    failed, ratio, cosine = measures(changed)
    check(not failed.any() and np.isfinite(changed).all(), 'Transfer exceeded the original shape limits')
    return changed, dict(projected_vertices=len(active), repaired_triangles=int(bad.sum()),
                         groups=int(groups), normal_min=float(cosine.min()),
                         area_min=float(ratio.min()), area_max=float(ratio.max()),
                         projection_mm=float(np.linalg.norm(changed - proposed, axis=1).max() * 10.),
                         total_shift_mm=float(np.linalg.norm(changed - vertices, axis=1).max() * 10.))


def transfer_hips(sides, *, pelvic_neighbors, tissue, **settings):
    """Return a separate joint candidate, pelvic neighbors and tissue arrays.

    Use the same arguments as fit_hips. Each neighbor is a closed (v, f)
    solid. The tissue (v, f) can include disconnected or open components.
    All input indices, frames and centimetre units are preserved.
    """
    import numpy as np
    from igl import predicates
    check = hip.anatomy._check
    fitted, fits = hip.fit_hips(sides, **settings)
    area, cosine = settings['max_area_change'], settings['min_normal_cos']

    def common(x):
        result = x.copy()
        for key, fit in fits.items():
            centre = np.asarray(fit['centre_cm'])
            joint = hip._point(sides[key]['joint_cm'])
            support = np.linalg.norm(hip._point(sides[key]['knee_cm']) - centre) / 2.
            r2 = ((x - centre)**2).sum(1) / support**2
            result += np.maximum(0., 1. - r2)[:, None]**3 * (joint - centre)
        return result

    def pelvic(x):
        y = common(x)
        for key, fit in fits.items():
            joint = hip._point(sides[key]['joint_cm'])
            w = np.clip((3. - np.linalg.norm(y - joint, axis=1) / fit['radius_cm']) / 2., 0., 1.)
            y += settings['socket_dilation'] * w[:, None] * (y - joint)
        return y

    def validate(pair, solid):
        if solid:
            x, f = hip.anatomy._solid(pair)
        else:
            frames, f = hip.anatomy._mesh(dict(vertices=[pair[0]], faces=pair[1]))
            x = frames[0]
        check(len(x) == len(pair[0]), 'Unreferenced transfer vertices')
        return x, f

    for key, fit in fits.items():
        x, f = validate(sides[key]['femur'], True)
        head = common(x)
        joint = hip._point(sides[key]['joint_cm'])
        w = np.clip(2. - np.linalg.norm(head - joint, axis=1) / fit['radius_cm'], 0., 1.)
        head += (1. - fit['radius_scale']) * w[:, None] * (joint - head)
        p, stamp = _repair(x, head, f, area, cosine)
        check(not predicates.find_self_intersections(p, f, True)[0], 'Folded transferred femur')
        fit['quality']['femur'] = stamp
        fitted[key]['femur'] = (p, f)
    extra, quality = {}, {}
    for name, pair in pelvic_neighbors.items():
        x, f = validate(pair, True)
        y, quality[name] = _repair(x, pelvic(x), f, area, cosine)
        check(not predicates.find_self_intersections(y, f, True)[0], 'Folded transferred pelvis')
        extra[name] = (y, f)
    x, f = validate(tissue, False)
    y, tissue_quality = _repair(x, pelvic(x), f, area, cosine)
    return fitted, extra, y, dict(hips=fits, pelvis=quality, tissue=tissue_quality)
