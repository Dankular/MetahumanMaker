"""Sparse, local weight transfer for a coarse skinned layer.

Find contacts from actual posed meshes and keep vertices on existing folds
locked. Every proposal still needs independent contact and deformation QA.
"""


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _mesh(points, triangles):
    import numpy as np
    x = np.ascontiguousarray(points, dtype=float)
    f = np.asarray(triangles)
    _check(x.ndim == f.ndim == 2 and f.shape[1] == x.shape[1] == 3 and len(x) and len(f)
           and f.dtype.kind in 'iu' and f.min() >= 0 and f.max() < len(x)
           and np.isfinite(x).all(), 'Invalid indexed mesh')
    return x, np.ascontiguousarray(f, dtype=np.int64)


def support(triangles, boundary, frames):
    """Scan all supplied pose frames. Each item is (skin vertices, tissue vertices)."""
    from igl import predicates
    import numpy as np
    struck, frozen, hits, counts = set(), set(), [], None
    for skin, cage in frames:
        x, f = _mesh(skin, triangles)
        p, b = _mesh(cage, boundary)
        counts = counts or (len(x), len(p))
        _check(counts == (len(x), len(p)), 'Changed topology during contact detection')
        cross = predicates.find_intersections(x, f, p, b)[1]
        folds = predicates.find_self_intersections(x, f)[1]
        struck.update(f[cross[:, 0]].ravel().tolist())
        frozen.update(f[folds].ravel().tolist())
        hits.append(len(cross))
    _check(len(hits) > 0, 'No geometry frames')
    return dict(contacts=sorted(struck), locked=sorted(frozen), crossings=hits)


def propose(recipient, donor, *, contacts, locked, max_influences):
    """Map only the contact core and its one-ring in the shared rest frame.

    Both meshes are (positions, triangles, weights) in the same bone order.
    Weights may be dense arrays or sparse matrices. Preserve every other row.
    """
    import igl
    import numpy as np
    from scipy.sparse import csr_matrix
    x, f = _mesh(*recipient[:2])
    v, tri = _mesh(*donor[:2])
    base, source = (csr_matrix(k[2], dtype=float) for k in (recipient, donor))
    _check(base.shape[0] == len(x) and source.shape == (len(v), base.shape[1])
           and type(max_influences) is int and max_influences > 0, 'Incompatible skin influences')
    for w in (base, source):
        _check(w.nnz and np.isfinite(w.data).all() and w.data.min() >= 0.
               and np.allclose(w.sum(1), 1., atol=1.e-5), 'Bad skin weights')
    for index in (contacts, locked):
        _check(not len(index) or (np.asarray(index).ndim == 1 and np.asarray(index).dtype.kind in 'iu'
               and min(index) >= 0 and max(index) < len(x)), 'Unknown support vertex')
    core = np.setdiff1d(contacts, locked)
    _check(len(core), 'No unlocked contact to transfer')
    region = np.unique(f[np.isin(f, contacts).any(1)])
    ids = np.setdiff1d(region, locked)
    _, parent, near = igl.point_mesh_squared_distance(x[ids], v, tri)
    faces = tri[parent]
    bary = igl.barycentric_coordinates(near, *v[faces].transpose(1, 0, 2))
    _check(np.isfinite(bary).all() and bary.min() >= -1.e-7 and np.allclose(bary.sum(1), 1.),
           'Unstable donor triangle')
    def compact(rows):
        order = np.argsort(-rows, axis=1, kind='stable')
        np.put_along_axis(rows, order[:, max_influences:], 0., axis=1)
        return rows / rows.sum(1, keepdims=True)
    interpolation = csr_matrix((np.maximum(0., bary).ravel(),
              (np.arange(len(ids)).repeat(3), faces.ravel())), shape=(len(ids),len(v)))
    transferred = compact((interpolation @ source).toarray())
    fade = np.where(np.isin(ids, core), 1., .5)[:, None]
    blended = compact(base[ids].toarray() * (1.-fade) + transferred * fade)
    result = base.tolil()
    result[ids] = blended
    result = result.tocsr()
    changed = np.flatnonzero((result-base).getnnz(axis=1))
    _check(np.isin(changed, ids).all() and len(changed), 'No local improvement candidate')
    extra = np.flatnonzero((np.asarray(base.sum(0)).ravel()==0.) & (np.asarray(result.sum(0)).ravel()>0.))
    return result, dict(core=core.tolist(), region=ids.tolist(), changed=changed.tolist(),
                        added_bones=extra.tolist(), max_influences=max_influences)
