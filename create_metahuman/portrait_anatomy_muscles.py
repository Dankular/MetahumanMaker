"""Passive two-head arm muscle registration on a calibrated skeletal component.

Supply the articulated high-resolution surfaces, not convex hulls or previous
simulation particles. Positions and skinning translations use centimetres.
The explicit fit controls and per-side measurements are retained so callers
can withhold a proposal independently of its apparent volume or clearance.
No active attachment, tetrahedron, or deformation target is inferred here.
"""

if __package__:
    from . import portrait_anatomy as geometry
else:
    import portrait_anatomy as geometry


def _skin(vertices, weights, matrices):
    import numpy as np
    maps = (weights @ matrices[:, :3].reshape(len(matrices), 12)).reshape(-1, 3, 4)
    return np.einsum('ijk,ik->ij', maps[:, :, :3], vertices) + maps[:, :, 3]


def _surface(raw, count):
    import numpy as np
    x, f, w = raw
    x, f = geometry._mesh(dict(vertices=[x], faces=f))
    w = np.asarray(w, dtype=float)
    geometry._check(w.shape == (len(x[0]), count) and np.isfinite(w).all() and
                    (w >= 0.).all() and np.allclose(w.sum(1), 1.), 'Invalid muscle binding')
    return x[0], f, w


def _distance(mesh, samples):
    import igl
    x, f = mesh[:2]
    # The source may have a local non-manifold seam. Winding numbers avoid
    # large sign changes from the nearest incident normal at that seam.
    if geometry._volume(x, f) < 0.:
        f = f[:, ::-1].copy()
    return igl.signed_distance(samples, x, f, igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]


def _samples(meshes, joint, axes, pitch, growth, budget):
    import numpy as np
    points = (np.vstack([v for v, _, _ in meshes]) - joint) @ axes
    low, high = points.min(0) - growth - 2. * pitch, points.max(0) + growth + 2. * pitch
    count = np.ceil((high - low) / pitch)
    geometry._check(np.isfinite(count).all() and count.min() >= 2 and count.prod() <= budget,
                    'Arm field exceeds sampling budget')
    rows = [np.arange(a, b, pitch) for a, b in zip(low, high)]
    shape = tuple(map(len, rows))
    grid = np.column_stack([row.ravel() for row in np.meshgrid(*rows, indexing='ij')])
    return grid @ axes.T + joint, shape, low @ axes.T + joint


def _influences(meshes, upper, lower, arm, forearm, samples):
    """Use one smooth interpolation on both sides of the head boundary.

    The humeral shaft follows the arm. Transition at the proximal shoulder
    using measured clavicular weights. The distal blend spans the shoulder-
    to-elbow axis by the measured overhang of the longer muscle. No origin
    or insertion pin is inferred from these FK support weights.
    """
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    points = np.vstack([v for v, _, _ in meshes])
    weights = np.vstack([w for _, _, w in meshes])
    length = np.linalg.norm(lower - upper)
    geometry._check(length > 0. and samples > 2, 'Missing arm span')
    axis = (lower - upper) / length
    u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    u /= np.linalg.norm(u)
    axes = np.stack([axis, u, np.cross(axis, u)]).T
    t = (points - upper) @ axis
    proximal, distal = -t.min(), t.max() - length
    active = np.flatnonzero(weights.max(0) > 1.e-6)
    geometry._check(0. < proximal < length and 0. < distal < length and arm != forearm
                    and arm in active and forearm in active, 'Source does not span the elbow')
    bins = np.linspace(t.min(), t.max(), samples)
    kernel = np.exp(-.5 * ((bins[:, None] - t[None, :]) / (bins[1] - bins[0])) ** 2)
    values = (kernel @ weights[:, active]) / kernel.sum(1, keepdims=True)
    model = PchipInterpolator(bins, values, axis=0)
    unit = np.eye(len(active))

    def ramp(x):
        x = np.clip(x, 0., 1.)
        return x ** 2 * (3. - 2. * x)

    def field(x):
        d = (x - upper) @ axis
        w = np.maximum(0., model(np.clip(d, bins[0], bins[-1])))
        w /= w.sum(1, keepdims=True)
        a = ramp(-d / proximal)[:, None]
        b = ramp((d - (length - distal)) / (2. * distal))[:, None]
        support = (1. - a) * unit[np.searchsorted(active, arm)] + a * w
        return (1. - b) * support + b * unit[np.searchsorted(active, forearm)]

    return axes, active, field


def _reserve(points, influences, active, matrices, skin, bones, cavity, surface, pitch):
    """Clip the shared rest envelope by all supplied skeletal and skin controls."""
    import igl
    import numpy as np
    reserve = np.full(len(points), -np.inf)
    for transform, surface_xyz in zip(matrices, skin[0], strict=True):
        q = _skin(points, influences, transform[active])
        for x, f, w in bones:
            posed = (_skin(x, w, transform), f)
            reserve = np.maximum(reserve, cavity + pitch - _distance(posed, q))
        lower, upper = q.min(0) - surface - pitch, q.max(0) + surface + pitch
        tri = surface_xyz[skin[1]]
        keep = ((tri.min(1) <= upper) & (tri.max(1) >= lower)).all(1)
        if keep.any():
            d = igl.point_mesh_squared_distance(q, surface_xyz, skin[1][keep])[0]
            reserve = np.maximum(reserve, surface + pitch - np.sqrt(d))
    return reserve


def _extract(values, shape, axes, pitch, origin, faces):
    import fast_simplification
    import igl
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from scipy.sparse.csgraph import connected_components
    from skimage.measure import marching_cubes
    field = gaussian_filter(values.reshape(shape), .5)
    geometry._check(field.min() < 0. < field.max(), 'Empty tissue in the control envelope')
    x, f, _, _ = marching_cubes(field, 0., allow_degenerate=False)
    x = x.astype(float) * pitch @ axes.T + origin
    groups, labels = connected_components(igl.adjacency_matrix(f.astype('i8')), directed=False)
    keep = labels == np.argmax(np.bincount(labels))
    f = np.searchsorted(np.flatnonzero(keep), f[keep[f].all(1)])
    x = x[keep]
    if len(f) > faces:
        candidate = fast_simplification.simplify(x.copy(), f.copy(), target_count=faces)
        try:
            return geometry._solid(candidate), int(groups)
        except ValueError:
            # Thin tendons can lose a manifold edge under unconstrained QEM.
            # Use libigl's intersection-blocking edge collapses on the original.
            geometry._solid((x, f))
            x, f, _, _ = igl.decimate(np.asfortranarray(x), np.asfortranarray(f, dtype='i4'),
                                      faces, True)
            geometry._check(len(f) <= faces, 'Could not meet the muscle triangle budget')
    # A numerical manifold check is necessary even if marching cubes or
    # reduction reports success. Source coverage is checked in both directions.
    return geometry._solid((x, f)), int(groups)


def _endpoints(mesh, axis):
    import numpy as np
    u = mesh[0] @ axis
    return mesh[0][[np.argmin(u), np.argmax(u)]], np.ptp(u)


def _coverage(before, after, direction):
    import igl
    import numpy as np
    x, f = after
    ends, _ = _endpoints(before, direction)
    d = lambda points: np.sqrt(igl.point_mesh_squared_distance(points, x, f)[0]) * 10.
    volume = geometry._volume(x, f)
    ref = abs(geometry._volume(*before[:2]))
    drift = _distance(before, x) * 10.
    return dict(reference_cm3=float(ref), volume_cm3=float(volume),
                loss_fraction=float(1. - volume / ref), source_max_mm=float(d(before[0]).max()),
                endpoints_mm=d(ends).tolist(), outward_mm=max(0., float(drift.max())),
                inward_mm=max(0., -float(drift.min())), faces=len(f))


def fit_pair(heads, bones, skin, *, upper_cm, lower_cm, arm, forearm, matrices, samples,
             pitch_mm, split_mm, contact_mm, skin_margin_mm, extension_mm, reach_mm,
             max_loss_fraction, target_faces, max_samples):
    """Propose two separate rest meshes and support weights for one arm.

    Each head or bone is a (points, faces, dense weights) tuple. Skin is
    (posed_points, faces). Supply rest-to-pose control matrices of shape
    (controls, joints, 4, 4) and explicit joint indices. Pass only measured
    motions projected onto the current bind. Re-evaluate the resulting meshes
    across the complete sequence with continuous collision detection.
    """
    import numpy as np
    from scipy.optimize import brentq
    check = geometry._check
    joints = np.asarray([upper_cm, lower_cm], dtype=float)
    mats = np.asarray(matrices, dtype=float)
    check(joints.shape == (2, 3) and np.isfinite(joints).all()
          and mats.ndim == 4 and mats.shape[2:] == (4, 4) and len(mats) > 0
          and np.isfinite(mats).all() and np.allclose(mats[:, :, 3], [0., 0., 0., 1.])
          and (np.linalg.det(mats[:, :, :3, :3]) > 0.).all(), 'Invalid arm controls')
    count = mats.shape[1]
    check(len(heads) == 2 and len(bones) and len(target_faces) == 2 and
          all(isinstance(n, int) and n >= 4 for n in target_faces)
          and all(isinstance(n, int) and 0 <= n < count for n in (arm, forearm))
          and isinstance(samples, int) and samples >= 3 and isinstance(max_samples, int)
          and 0 < max_samples and samples <= max_samples, 'Invalid muscle sampling controls')
    bounds = [pitch_mm, split_mm, contact_mm, skin_margin_mm, extension_mm, reach_mm]
    check(np.isfinite(bounds).all() and 0. < contact_mm <= split_mm <= reach_mm
          and 0. < pitch_mm <= 2. * extension_mm <= 2. * reach_mm and 0. < skin_margin_mm
          and 0. <= max_loss_fraction < 1., 'Invalid muscle fit bounds')
    src = [_surface(mesh, count) for mesh in heads]
    skeleton = [_surface(mesh, count) for mesh in bones]
    surface = geometry._mesh(dict(vertices=skin[0], faces=skin[1]))
    check(len(surface[0]) == len(mats), 'Skin and skeleton use different controls')
    pitch, space, cavity, margin, growth, _ = np.asarray(bounds) / 10.
    axes, active, field = _influences(src, *joints, arm, forearm, samples)
    grid, shape, origin = _samples(src, joints[0], axes, pitch, growth, max_samples)
    distances = np.stack([_distance(m, grid) for m in src])
    check(np.isfinite(distances).all(), 'Invalid tissue field')
    mask = np.flatnonzero(distances.min(0) < growth + pitch)
    check(len(mask) > 0, 'Empty source support')
    probes = grid[mask]
    reserve = _reserve(probes, field(probes), active, mats, surface, skeleton, cavity, margin, pitch)
    split = (distances[0, mask] - distances[1, mask]) / 2.

    # A thin terminal region can otherwise vanish while the bulk and the
    # reduced geometry still pass. Reserve each source end in the bisector.
    for j, mesh in enumerate(src):
        ends, span = _endpoints(mesh, axes[:, 0])
        radius = span / (samples - 1)
        check(radius > 0., 'No longitudinal muscle support')
        for end, distance in zip(ends, _distance(src[1 - j], ends)):
            amount = max(0., (space + pitch - distance) / 2.)
            if amount:
                radius2 = ((probes - end) ** 2).sum(1) / radius ** 2
                split -= (-1.) ** j * amount * np.maximum(0., 1. - radius2) ** 3
    result, info = [], []
    for j, mesh in enumerate(src):
        cut = np.maximum((-1.) ** j * split + space / 2., reserve)
        reference = abs(geometry._volume(*mesh[:2]))
        check(reference > 0., 'No measurable source volume')

        def measure(r):
            signed = np.maximum(distances[j, mask] - r, cut)
            return np.clip(.5 - signed / pitch, 0., 1.).sum() * pitch ** 3 / reference - 1.

        # Reserve half a cell for thin features. Controlled growth never
        # bypasses the bone, skin or inter-head envelopes.
        extension = pitch / 2.
        if measure(extension) < 0.:
            extension = brentq(measure, extension, growth) if measure(growth) > 0. else growth
        values = distances[j] - extension
        values[mask] = np.maximum(values[mask], cut)
        (points, faces), groups = _extract(values, shape, axes, pitch, origin, target_faces[j])
        stats = _coverage(mesh, (points, faces), axes[:, 0])
        check(max(stats['endpoints_mm']) <= reach_mm, 'Lost a source muscle end')
        check(stats['outward_mm'] <= reach_mm, 'Tissue escaped its source envelope')
        check(abs(stats['loss_fraction']) <= max_loss_fraction, 'Excessive rest volume change')
        weights = np.zeros((len(points), count))
        weights[:, active] = field(points)
        check((weights >= 0.).all() and np.allclose(weights.sum(1), 1.), 'Invalid support transfer')
        info.append(dict(**stats, field_components=groups, extension_mm=float(extension * 10.)))
        result.append((points, faces, weights))
    return result, dict(layers=info, samples=int(len(grid)), controls=len(mats),
                        active_joints=active.tolist(), native=False, contacts_verified=False)
