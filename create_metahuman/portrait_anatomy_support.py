"""Calibrate passive muscle skin weights against posed triangle areas.

All poses are measured rest-to-component transforms. This worker preserves
the vertices, triangles and support sets except for explicitly excluded
donor influences. The caller must test collisions independently afterwards.
"""

if __package__:
    from . import portrait_anatomy_muscles as muscle
else:
    import portrait_anatomy_muscles as muscle


def _ratios(x, f, w, matrices, area):
    import igl
    import numpy as np
    posed = np.stack([muscle._skin(x, w, step) for step in matrices])
    return posed, np.stack([igl.doublearea(p, f) / area for p in posed])


def _solve(points, faces, weights, matrices, pre, reference, failed, pair,
           low, high, regularization, max_entries):
    """Adjust two existing influences in the one-ring around compressed faces."""
    import numpy as np
    from scipy.optimize import least_squares
    check = muscle.geometry._check
    source, target = pair
    touched = np.unique(faces[failed])
    free = np.unique(faces[np.isin(faces, touched).any(1)])
    free = free[(weights[free, target] > 0.) & (weights[free, source] > 0.)]
    changed = np.isin(faces, free).any(1)
    tri = faces[changed]
    check(len(free) and (len(matrices) * len(tri) * (len(free) + 1) <= max_entries),
          'Missing shared influences or excessive support region')
    key = np.zeros(len(weights), dtype=int)
    key[free] = np.arange(1, len(free) + 1)
    lookup = key[tri]
    before = pre[:, tri]
    # The transfer variable changes the two weights by equal and opposite
    # amounts. Its derivative in each pose is the difference of the two LBS
    # transforms applied to the same rest vertex.
    motion = matrices[:, target, :3] - matrices[:, source, :3]
    dp = np.einsum('tij,kj->tki', motion[:, :, :3], points[free]) + motion[:, None, :, 3]
    delta = np.pad(dp, ((0, 0), (1, 0), (0, 0)))[:, lookup]
    square = reference[changed][None, :] ** 2

    def normals(u):
        p = before + delta * np.r_[0., u][None, lookup, None]
        n = np.cross(p[:, :, 1] - p[:, :, 0], p[:, :, 2] - p[:, :, 0])
        return p, n

    def limits(u):
        _, n = normals(u)
        ratio2 = (n ** 2).sum(-1) / square
        # Reserve 5% of the permitted area change. Only the original limits
        # are used when validating all final triangles.
        return np.r_[ratio2.ravel() - (1. - .95 * (1. - low)) ** 2,
                     (1. + .95 * (high - 1.)) ** 2 - ratio2.ravel()]

    def residual(u):
        return np.r_[regularization * u, np.minimum(0., limits(u))]

    def jacobian(u):
        p, n = normals(u)
        directed = np.roll(p, -1, axis=2) - np.roll(p, 1, axis=2)
        der = 2. * (np.cross(delta, directed) * n[:, :, None]).sum(-1) / square[:, :, None]
        jac = np.zeros((len(matrices), len(tri), len(free) + 1))
        np.put_along_axis(jac, lookup[None], der, axis=2)
        flat = jac[:, :, 1:].reshape(-1, len(free))
        return np.vstack([regularization * np.eye(len(u)),
                          (limits(u) < 0.)[:, None] * np.vstack((flat, -flat))])

    bounds = -weights[free, target], weights[free, source]
    fit = least_squares(residual, np.zeros(len(free)), jac=jacobian, bounds=bounds,
                        ftol=1.e-7, max_nfev=250)
    check(fit.success and np.isfinite(fit.x).all(), 'Support adjustment did not converge')
    result = weights.copy()
    result[free, target] += fit.x
    result[free, source] -= fit.x
    return result, dict(vertices=len(free), evaluations=int(fit.nfev),
                        max_transfer=float(abs(fit.x).max()))


def balance(meshes, matrices, *, arm, forearm, excluded, min_area, max_area,
            proximal_scale, regularization, max_entries):
    """Return a new two-head support proposal with independent per-head results.

    Proximal spill is blended toward the upper-arm driver. Remaining skinning
    distortion around the elbow is addressed with bounded least squares.
    The area limits are ratios relative to each original rest triangle.
    """
    import igl
    import numpy as np
    check = muscle.geometry._check
    m = np.asarray(matrices, dtype=float)
    check(m.ndim == 4 and len(m) and m.shape[2:] == (4, 4) and np.isfinite(m).all()
          and np.allclose(m[:, :, 3], [0., 0., 0., 1.])
          and (np.linalg.det(m[:, :, :3, :3]) > 0.).all(), 'Invalid pose controls')
    check(len(meshes) == 2 and np.isfinite([min_area, max_area, proximal_scale, regularization]).all()
          and 0. < min_area < 1. < max_area and 0. < proximal_scale <= 1.
          and regularization > 0. and isinstance(max_entries, int) and max_entries > 0,
          'Invalid support limits')
    n = m.shape[1]
    check(arm != forearm and arm not in excluded and forearm not in excluded
          and all(isinstance(j, int) and 0 <= j < n for j in (arm, forearm, *excluded)),
          'Missing or excluded limb joint')
    support = np.ones(n, dtype=bool)
    support[[arm, forearm]] = False
    result, info = [], []
    for mesh in meshes:
        x, f, raw = muscle._surface(mesh, n)
        area = igl.doublearea(x, f)
        _, original = _ratios(x, f, raw, m, area)
        w = raw.copy()
        removed = w[:, list(excluded)].sum(1)
        w[:, list(excluded)] = 0.
        check((w.sum(1) > 0.).all(), 'All influences excluded')
        w /= w.sum(1, keepdims=True)
        w[:, arm] += (1. - proximal_scale) * w[:, support].sum(1)
        w[:, support] *= proximal_scale
        pre, ratio = _ratios(x, f, w, m, area)
        failed = ((ratio <= min_area) | (ratio >= max_area)).any(0)
        solver = None
        if failed.any():
            w, solver = _solve(x, f, w, m, pre, area, failed, (arm, forearm),
                               min_area, max_area, regularization, max_entries)
        check(np.all(w >= 0.) and np.allclose(w.sum(1), 1.) and not np.any(w[raw == 0.] > 0.),
              'Unnormalized weights or new influence')
        _, final = _ratios(x, f, w, m, area)
        check(final.min() > min_area and final.max() < max_area,
              'A triangle still exceeds the area limits')
        info.append(dict(solver=solver, peak_exclusion=float(removed.max()),
                         before_min=float(original.min()), before_max=float(original.max()),
                         after_min=float(final.min()), after_max=float(final.max())))
        result.append((x, f, w))
    return result, dict(layers=info, controls=len(m), contacts_verified=False, native=False)
