"""Limit a captured post-skin response at local self-contact.

The original FK body, triangle identifiers and displacements stay fixed.
Only the response coefficients at newly intersecting triangles may change.
Use full centimetre-space arrays and explicit non-overlapping motion ranges.
No actor-specific identifiers, tuning or asset writes.
"""
if __package__:
    from .portrait_anatomy import _check
else:
    from portrait_anatomy import _check


def _pairs(x, triangles, active):
    """Include contacts with all unchanged neighbors, preserving pair identities."""
    import numpy as np
    from igl import predicates
    patch = x[triangles[active].ravel()]
    block = x[triangles]
    near = np.flatnonzero(((block.max(1) >= patch.min(0)) & (block.min(1) <= patch.max(0))).all(1))
    hits = predicates.find_self_intersections(x, triangles[near])[1]
    return {tuple(sorted((int(i), int(j)))) for i, j in near[hits] if active[i] or active[j]}


def _fraction(ipc, start, end):
    """Bound a displacement step with IPC on one pair of disjoint faces."""
    import igl
    import numpy as np
    f = np.asfortranarray([[0, 1, 2], [3, 4, 5]], dtype='i4')
    edges = np.asfortranarray(igl.edges(f.astype('i8')), dtype='i4')
    a, b = np.asfortranarray(start), np.asfortranarray(end)
    mesh = ipc.CollisionMesh(a, edges, f)
    mesh.can_collide = ipc.make_vertex_patches_filter(np.repeat([0, 1], 3).astype('i4'))
    step = float(ipc.compute_collision_free_stepsize(mesh, a, b, 0.))
    _check(0. < step < 1., 'No positive IPC response bound')
    return step


def _smooth(weights, limits):
    """Ease in and out at the measured motion boundaries. Never affect other ranges."""
    import numpy as np
    for (row, start, end), values in limits.items():
        first, last = min(t for t, _ in values), max(t for t, _ in values)
        _check(start < first <= last < end - 1, 'No room to ease at a motion boundary')
        floor = min(v for _, v in values)
        frames = np.arange(start, end)
        blend = np.minimum(1., np.minimum((frames - start) / (first - start),
                                           (end - 1 - frames) / (end - 1 - last)))
        weights[frames, row] = 1. - (1. - floor) * blend ** 2 * (3. - 2. * blend)
    _check((weights > 0.).all() and (weights <= 1.).all(), 'Lost a response sample')


def limit(vertices, faces, patch, offsets, motions, *, max_passes, ipc=None):
    """Return one temporal coefficient per frame and patch row, plus a replay log.

    vertices is unmodified FK skin [time, vertex, 3]. offsets is the original
    post-skin delta [time, patch row, 3] with any edge taper already applied.
    Each motion is [inclusive start, exclusive stop]. The first and last
    sample of every motion are immutable. Old triangle crossings remain in
    the report.  IPC bounds the response at a frame, not the time interval
    between two poses. Replay the result against internal layers separately.
    """
    import numpy as np
    if ipc is None:
        import ipctk as ipc
    x, f = np.asarray(vertices, dtype=float), np.asarray(faces)
    ids, delta = np.asarray(patch), np.asarray(offsets, dtype=float)
    _check(x.ndim == 3 and x.shape[-1] == 3 and len(x) and np.isfinite(x).all()
           and f.ndim == 2 and f.shape[1] == 3 and len(f) and f.dtype.kind in 'iu'
           and f.min() >= 0 and f.max() < x.shape[1], 'Invalid contact geometry')
    _check(ids.ndim == 1 and len(ids) and ids.dtype.kind in 'iu' and ids.min() >= 0
           and ids.max() < x.shape[1] and len(np.unique(ids)) == len(ids)
           and delta.shape == (len(x), len(ids), 3) and np.isfinite(delta).all(),
           'Invalid response correspondence')
    _check(isinstance(max_passes, int) and max_passes > 0, 'Invalid pass budget')
    f = np.ascontiguousarray(f, dtype=np.int64)
    ranges = {}
    for start, end in motions:
        _check(isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(x)
               and not any(i in ranges for i in range(start, end)), 'Invalid motion ranges')
        ranges.update({i: (start, end) for i in range(start, end)})
    active = np.isin(f, ids[np.any(delta != 0., axis=(0, 2))]).any(1)
    _check(active.any(), 'Missing response region')
    rows = {int(vertex): row for row, vertex in enumerate(ids)}
    weights = np.ones(delta.shape[:2])
    limits, attempts = {}, []
    baseline = [_pairs(v, f, active) for v in x]
    changed = range(len(x))
    for iteration in range(max_passes + 1):
        hits = {}
        for i in changed:
            v = x[i].copy()
            v[ids] += delta[i] * weights[i, :, None]
            extra = sorted(_pairs(v, f, active) - baseline[i])
            if not extra:
                continue
            _check(i in ranges, 'Unexpected contact outside a motion')
            hits[str(i)] = [list(pair) for pair in extra]
            for pair in extra:
                indices = f[list(pair)].ravel()
                _check(len(np.unique(indices)) == 6, 'Adjacent faces require a topology correction')
                step = _fraction(ipc, x[i, indices], v[indices])
                for index in indices:
                    if index in rows and np.any(delta[i, rows[index]]):
                        row = rows[index]
                        limits.setdefault((row, *ranges[i]), []).append((i, weights[i, row] * step))
        attempts.append(hits)
        if not hits:
            break
        _check(iteration < max_passes, 'Contact response did not converge')
        previous = weights.copy()
        _smooth(weights, limits)
        changed = np.flatnonzero(np.any(previous != weights, axis=1))
        _check(len(changed) and np.all(weights <= previous), 'No monotone response correction')
    corrected = delta * weights[:, :, None]
    maximum = lambda v: float(np.linalg.norm(v, axis=2).max() * 10.) if len(v) else 0.
    return weights, dict(frames=len(x), attempts=attempts,
        prior_pairs_per_frame=[len(pairs) for pairs in baseline],
        rows=np.flatnonzero((weights != 1.).any(0)).tolist(),
        changed_frames=np.flatnonzero((weights != 1.).any(1)).tolist(),
        unverified_intervals=len(x) - 1, minimum_weight=float(weights.min()),
        peak_correction_mm=maximum(corrected - delta),
        original_step_mm=maximum(np.diff(delta, axis=0)),
        corrected_step_mm=maximum(np.diff(corrected, axis=0)),
        retained_l2=float(np.linalg.norm(corrected) / np.linalg.norm(delta)))
