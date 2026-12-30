"""Convert verified two-layer position targets to rest-length shear supports.

Single point-to-triangle springs allow rotation about the projected point. Use
the same positive barycentric support nodes as individual links. No new bone,
attachment site, or pin is inferred. Parameters are engineering hypotheses,
not measured tissue properties. Recheck all simulated frames with the
portrait_anatomy contacts worker before using any candidate.
"""


def shear_links(vertices_cm, boundary, layer, point, face, barycentric, *,
                young_pa, poisson, interface_scale):
    """Return unique undirected endpoints, N/m stiffness and rest lengths.

    The source point's tributary area is a third of each incident face area.
    Split the shear budget between reciprocal layer directions, and between
    corners according to their existing barycentric weights. The axial
    stiffness estimate is G * area / chord length. interface_scale is the
    caller's explicit fraction of this reference value.
    """
    import numpy as np
    v = np.asarray(vertices_cm, float) * .01
    b, label, p, f = map(np.asarray, (boundary, layer, point, face))
    w = np.asarray(barycentric, float)
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
            or label.shape != (len(v),) or label.dtype.kind not in 'iu' or len(np.unique(label)) != 2):
        raise ValueError('Expected finite vertices for two labelled volumes')
    if (p.ndim != 1 or not p.size or f.shape != (p.size, 3) or w.shape != f.shape
            or b.ndim != 2 or b.shape[1] != 3 or not len(b)
            or any(t.dtype.kind not in 'iu' or t.min() < 0 or t.max() >= len(v) for t in (p, f, b))
            or not np.isfinite(w).all() or np.any(w < 0.) or not np.allclose(w.sum(1), 1., atol=1e-6, rtol=0.)):
        raise ValueError('Invalid surface or barycentric target')
    if (not np.isfinite([young_pa, poisson, interface_scale]).all() or young_pa <= 0.
            or not -1. < poisson < .5 or not 0. < interface_scale <= 1.):
        raise ValueError('Invalid elastic properties')
    if ((label[b] != label[b[:, :1]]).any() or (label[p, None] == label[f]).any()
            or len(np.unique(label[p])) != 2 or len(np.unique(p)) != len(p)):
        raise ValueError('Expected one cross-layer target per point, in both directions')
    members = set(map(tuple, np.sort(b, axis=1)))
    if len(members) != len(b) or any(row not in members for row in map(tuple, np.sort(f, axis=1))):
        raise ValueError('Missing or duplicated boundary triangle')
    x, y, z = v[b].transpose(1, 0, 2)
    share = np.linalg.norm(np.cross(y - x, z - x), axis=1) / 6.
    area = np.bincount(b.ravel().astype(np.int64), np.repeat(share, 3), minlength=len(v))
    if np.any(share <= 0.) or np.any(area[p] <= 0.):
        raise ValueError('Degenerate boundary or unbound point')
    w = w / w.sum(axis=1, keepdims=True)
    target, corner = np.nonzero(w > 0.)
    endpoints = np.column_stack((p[target], f[target, corner])).astype(np.int64)
    links, inverse = np.unique(np.sort(endpoints, axis=1), axis=0, return_inverse=True)
    length = np.linalg.norm(v[links[:, 0]] - v[links[:, 1]], axis=1)
    if np.any(length <= 0.):
        raise ValueError('Coincident support nodes')
    support = np.bincount(inverse.ravel(), area[p[target]] * w[target, corner] / 2.)
    shear = young_pa / (2. * (1. + poisson))
    stiffness = shear * interface_scale * support / length
    if not np.isfinite(stiffness).all() or np.any(stiffness <= 0.):
        raise ValueError('Unusable stiffness')
    return dict(endpoints=links, stiffness_n_m=stiffness, rest_mm=length * 1000.,
                support_m2=support, shear_pa=float(shear), interface_scale=float(interface_scale))


def measure(links, frames_cm):
    """Measure strains against the nonzero rest lengths over actual samples."""
    import numpy as np
    e, rest = np.asarray(links['endpoints']), np.asarray(links['rest_mm'], float)
    v = np.asarray(frames_cm, float)
    if (v.ndim != 3 or v.shape[-1] != 3 or len(v) == 0 or not np.isfinite(v).all()
            or e.ndim != 2 or e.shape[1] != 2 or not len(e) or e.dtype.kind not in 'iu'
            or e.min() < 0 or e.max() >= v.shape[1] or rest.shape != (len(e),)
            or not np.isfinite(rest).all() or np.any(rest <= 0.)):
        raise ValueError('Invalid motion or links')
    lengths = np.linalg.norm(v[:, e[:, 0]] - v[:, e[:, 1]], axis=2) * 10.
    strain = lengths / rest - 1.
    worst = np.unravel_index(abs(strain).argmax(), strain.shape)
    return dict(min_strain=float(strain.min()), max_strain=float(strain.max()),
                max_length_change_mm=float(np.abs(lengths - rest).max()),
                worst_frame=int(worst[0]), worst_link=e[worst[1]].tolist())
