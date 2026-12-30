"""Transfer a paired tetrahedral region between two approved bind poses.

The inputs share an X-lateral, Z-up component frame in centimetres. The two
rigs can have different proportions, but must have the same orientation.
The output is a rest proposal only. Retest contacts before using its geometry.
"""


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _frame(record):
    import numpy as np
    center, lower, upper = [np.asarray(record[k], dtype=float)
                            for k in ('carrier', 'lower', 'upper')]
    _check(center.shape == (3,) and lower.shape == upper.shape == (2, 3)
           and np.isfinite(np.vstack((center, lower, upper))).all(), 'Bad registration landmarks')
    for pair in (lower, upper):
        _check(pair[0, 0] > center[0] > pair[1, 0], 'Order pairs positive X then negative X')
    height = upper[:, 2] - lower[:, 2]
    _check((height > 0.).all(), 'Inverted longitudinal landmarks')
    return center, float(lower[0, 0] - lower[1, 0]), height


def _vertices(points):
    import numpy as np
    x = np.asarray(points, dtype=float)
    _check(x.ndim == 2 and x.shape[1] == 3 and len(x) and np.isfinite(x).all(),
           'Invalid component coordinates')
    return x


def _elements(index, count, size):
    import numpy as np
    rows = np.asarray(index)
    _check(rows.ndim == 2 and rows.shape[1] == size and len(rows)
           and rows.dtype.kind in 'iu' and rows.min() >= 0 and rows.max() < count
           and (np.diff(np.sort(rows, axis=1), axis=1) > 0).all(), 'Invalid element indices')
    return np.ascontiguousarray(rows, dtype=np.int64)


def fit(points_cm, tetrahedra, *, source, recipient, midline_mm):
    """Preserve each tetrahedron's signed volume while matching transverse
    span and longitudinal distance between the two landmark midpoints.

    The measured transverse and longitudinal scale factors determine depth
    by the unit determinant constraint. No per-side translations or cuts.
    """
    import numpy as np
    x = _vertices(points_cm)
    t = _elements(tetrahedra, len(x), 4)
    origin, width, heights = _frame(source)
    target, span, raised = _frame(recipient)
    _check(np.isfinite(midline_mm) and midline_mm >= 0., 'Invalid midline clearance')
    sign = np.sign(x[:, 0] - origin[0])
    _check(set(np.unique(sign)) == {-1., 1.} and not np.ptp(sign[t], axis=1).any(),
           'Require independent material islands on both sides')
    sx, sz = span / width, raised.sum() / heights.sum()
    scale = np.array([sx, 1. / (sx * sz), sz])
    fitted = (x - origin) * scale + target
    clearance = float((sign * (fitted[:, 0] - target[0])).min() * 10.)
    _check(np.isfinite(fitted).all() and clearance > midline_mm, 'Insufficient midline clearance')
    def volumes(p):
        return np.linalg.det(p[t[:, 1:]] - p[t[:, :1]])
    before, after = volumes(x), volumes(fitted)
    _check(np.isfinite(before).all() and (before != 0.).all()
           and np.allclose(before, after, rtol=1.e-8, atol=0.), 'Signed volume changed')
    return fitted, dict(scale=scale.tolist(), midline_mm=clearance,
                        height_error_mm=((heights * sz - raised) * 10.).tolist(),
                        max_relative_volume_change=float(np.max(np.abs(after / before - 1.))),
                        tetrahedra=len(t), vertices=len(fitted))


def project(points_cm, boundary, patch_cm, *, radius_cm):
    """Return triangle parents, barycentric weights and component offsets.

    Surface positions are weighted triangle positions minus these offsets.
    A new rest attachment does not make an old physics cache transferable.
    """
    import igl
    import numpy as np
    x, y = _vertices(points_cm), _vertices(patch_cm)
    f = _elements(boundary, len(x), 3)
    _check(np.isfinite(radius_cm) and radius_cm > 0., 'Invalid projection radius')
    d, face, near = igl.point_mesh_squared_distance(y, x, f)
    _check(np.isfinite(d).all() and (d >= 0.).all() and d.max() <= radius_cm**2,
           'Attachment outside projection radius')
    tri = f[face]
    _check((x[tri, 0] * y[:, None, 0] > 0.).all(), 'Cross-midline attachment')
    weights = igl.barycentric_coordinates(near, *x[tri].transpose(1, 0, 2))
    _check(np.isfinite(weights).all() and weights.min() >= -1.e-7
           and np.allclose(weights.sum(1), 1.), 'Invalid barycentric projection')
    weights = np.maximum(weights, 0.)
    weights /= weights.sum(1, keepdims=True)
    points = (x[tri] * weights[:, :, None]).sum(1)
    _check(np.allclose(points, near, rtol=0., atol=1.e-6), 'Closest point reconstruction failed')
    return dict(parents=tri, weights=weights, offsets_cm=points - y)
