"""Local portrait corrections in centimetres on the posed native surface.

The host provides two independently sampled contact grids, the rig's affine
skinning transform and the registered view measurements. No import or actor
selection takes place here. libigl is used for exact triangle pair checks.
"""


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _smooth(x):
    import numpy as np

    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def _seams(points, triangles, active):
    """Match both ends of each pre-existing triangle intersection.

    A vertical field can separate previously overlapping banks even when
    sampled seal columns remain fixed. These extra constraints reduce that
    error. Exact intersections are independently retested after quantization.
    """
    import numpy as np
    from igl import predicates

    tri = triangles[active[triangles].any(1)]
    _, ix, coplanar = predicates.find_self_intersections(np.ascontiguousarray(points), tri)
    _require(not np.any(coplanar), "Ambiguous coplanar contact")
    pairs = []
    for first, second in ((0, 1), (1, 0)):
        left, right = tri[ix[:, first]], tri[ix[:, second]]
        a, b, c = points[right].transpose(1, 0, 2)
        for j in range(3):
            start = points[left[:, j]]
            end = points[left[:, (j + 1) % 3]]
            mat = np.stack([a - b, a - c, end - start], 2)
            good = np.where(abs(np.linalg.det(mat)) > 1.0e-13)[0]
            u, v, t = np.linalg.solve(mat[good], (a - start)[good, ..., None])[..., 0].T
            use = (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
            ids = good[use]
            bary = np.stack((1 - u[use] - v[use], u[use], v[use]), 1)
            src = np.zeros_like(bary)
            src[:, j] = 1 - t[use]
            src[:, (j + 1) % 3] = t[use]
            pairs.append((np.stack((left[ids], right[ids]), 1), np.stack((src, bary), 1)))
    indices, weights = map(np.concatenate, zip(*pairs, strict=True))
    return indices, np.clip(weights, 0.0, 1.0)


def _valid_contacts(pair, n):
    import numpy as np

    ix, w = map(np.asarray, pair)
    _require(
        ix.shape == w.shape
        and ix.shape[1:] == (2, 3)
        and len(ix) >= 40
        and ix.dtype.kind in "iu"
        and ix.min() >= 0
        and ix.max() < n
        and np.isfinite(w).all()
        and w.min() >= -1.0e-12
        and np.allclose(w.sum(2), 1.0),
        "Invalid paired lip samples",
    )
    return ix, w


def _gap(points, pair):
    import numpy as np

    ix, w = pair
    z = points[:, 2]
    banks = np.sum((z[ix] - z.mean()) * w, axis=2)
    return 10.0 * (banks[:, 0] - banks[:, 1])


def _solve(points, triangles, tip, target, contacts, intersections):
    """Minimize spatial strain and seal drift with a one-sided contact margin."""
    import numpy as np
    from scipy.sparse import csr_matrix, eye, diags
    from scipy.sparse.linalg import spsolve

    pairs, weights = contacts

    def rows(orders):
        ix, w = orders
        return csr_matrix(
            (
                (w * np.array([1.0, -1.0])[None, :, None]).ravel(),
                (np.repeat(np.arange(len(ix)), 6), ix.ravel()),
            ),
            shape=(len(ix), len(points)),
        )

    # At native float32 resolution a touching pair can quantize to open.
    # Bias only those submicron contacts towards a closed, shared seal.
    gap = _gap(points, contacts)
    desired = np.where((gap >= -0.0002) & (gap <= 0.0), -0.00065, 0.0)
    seam = rows((pairs, weights))
    extra = rows(intersections)
    subset = triangles[(target[triangles] > 0).any(1)]
    edge = np.unique(
        np.sort(np.vstack([subset[:, [0, 1]], subset[:, [1, 2]], subset[:, [2, 0]]]), axis=1), axis=0
    )
    lengths = np.maximum(0.02, np.linalg.norm(points[edge[:, 0]] - points[edge[:, 1]], axis=1) * 10.0)
    difference = csr_matrix(
        (np.tile([1.0, -1.0], len(edge)), (np.repeat(np.arange(len(edge)), 2), edge.ravel())),
        shape=(len(edge), len(points)),
    )
    gradient = diags(1 / lengths) @ difference
    active = np.flatnonzero(target > 0)
    for _ in range(32):
        i = active.searchsorted(tip)
        _require(i < len(active) and active[i] == tip, "No upward field at the mouth corner")
        s = seam[:, active]
        m = extra[:, active]
        g = gradient[:, active]
        matrix = (eye(len(active)) + 10000 * (m.T @ m) + 0.4 * (g.T @ g) + 160000 * (s.T @ s)).tolil()
        rhs = target[active] + 160000 * (s.T @ desired)
        matrix[i, i] += 1.0e6
        rhs[i] += 1.0e6
        y = spsolve(matrix.tocsc(), rhs)
        _require(np.isfinite(y).all(), "Non-finite corner field")
        if y.min() >= -1.0e-8:
            weight = np.zeros_like(target)
            weight[active] = np.maximum(y, 0.0)
            return weight
        active = active[y >= 0]
    raise ValueError("No one-sided corner field")


def _geometry(before, after, tri):
    """Exact pair changes, triangle orientation and local area ratios."""
    import numpy as np
    from igl import predicates

    changed = np.any(before != after, axis=1)
    local = tri[changed[tri].any(1)]
    _require(len(local) > 0, "No moved triangles")

    def area(x):
        a, b, c = x[local].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    a, b = area(before), area(after)
    _require((np.linalg.norm(a, axis=1) > 0).all(), "Degenerate contact mesh")
    ratio = np.linalg.norm(b, axis=1) / np.linalg.norm(a, axis=1)
    lo = np.minimum(before[local].min((0, 1)), after[local].min((0, 1))) - 0.15
    hi = np.maximum(before[local].max((0, 1)), after[local].max((0, 1))) + 0.15
    cells = tri[
        (
            (np.maximum(before[tri], after[tri]).max(1) >= lo)
            & (np.minimum(before[tri], after[tri]).min(1) <= hi)
        ).all(axis=1)
    ]

    def intersection(x):
        _, matches, _ = predicates.find_self_intersections(np.ascontiguousarray(x), cells)
        return {tuple(sorted(map(int, p))) for p in matches}

    old, new = map(intersection, (before, after))
    return dict(
        inversions=int(np.sum((a * b).sum(1) <= 0)),
        new_pairs=len(new - old),
        released_pairs=len(old - new),
        existing_pairs=len(old),
        area_ratio=[float(ratio.min()), float(ratio.max())],
    )


def corner(rest, linear, shift, triangles, *, tip, upper, lower, locked, contacts, withheld, lift_mm=0.6):
    """Return a float32 replacement rest mesh and per-step safety data, or fail closed.

    The motion axis is +Z in the posed frame. upper and lower contain the
    native outer lip curves including their shared commissure. Both grids
    contain paired triangle IDs and barycentric weights. Withheld samples
    never participate in the solve. Existing penetration is not repaired.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    rest = np.asarray(rest, dtype="<f4").astype(float)
    linear, shift, triangles, locked, upper, lower = map(
        np.asarray, (linear, shift, triangles, locked, upper, lower)
    )
    n = len(rest)
    _require(
        rest.shape == (n, 3)
        and linear.shape == (n, 3, 3)
        and shift.shape == (n, 3)
        and all(np.isfinite(x).all() for x in (rest, linear, shift))
        and triangles.ndim == 2
        and triangles.shape[1] == 3
        and triangles.dtype.kind in "iu"
        and triangles.min() >= 0
        and triangles.max() < n
        and locked.shape == (n,)
        and locked.dtype.kind == "b"
        and all(
            a.ndim == 1 and a.dtype.kind in "iu" and a.min() >= 0 and a.max() < n and tip in a
            for a in (upper, lower)
        )
        and 0 < lift_mm <= 0.6,
        "Invalid posed mouth",
    )
    contacts, withheld = (_valid_contacts(a, n) for a in (contacts, withheld))

    def stations(x):
        return {tuple(a.ravel()) + tuple(w.ravel()) for a, w in zip(*x, strict=True)}

    _require(not stations(contacts) & stations(withheld), "Holdouts repeat the fit contacts")

    def pose(p):
        return np.einsum("nij,nj->ni", linear, p) + shift

    before = pose(rest)
    distance = np.linalg.norm(before - before[tip], axis=1) * 10.0
    fixed = np.r_[upper[distance[upper] >= 2.0], lower[distance[lower] >= 3.0]]
    _require(len(fixed) > 0 and not locked[tip], "No protected shape")
    target = _smooth((8.0 - distance) / (8.0 - 0.65)) * _smooth(
        cKDTree(before[fixed]).query(before)[0] * 10.0 / 2.0
    )
    target[locked] = 0.0
    extra = _seams(before, triangles, distance < 9.0)
    weights = _solve(before, triangles, tip, target, contacts, extra)
    active = weights > 1.0e-8
    delta = np.linalg.solve(linear[active], (weights[active, None] * [0.0, 0.0, 1.0])[..., None])[..., 0]
    steps = []
    for lift in (lift_mm / 3, 2 * lift_mm / 3, lift_mm):
        test = rest.copy()
        test[active] += lift * 0.1 * delta
        test = test.astype("<f4")
        after = pose(test)
        checks = _geometry(before, after, triangles)
        bounds = checks["area_ratio"]
        _require(
            not any(checks[k] for k in ("inversions", "new_pairs", "released_pairs"))
            and 0.72 <= bounds[0] <= bounds[1] <= 1.32,
            "Unsafe local mouth deformation",
        )
        motion = np.linalg.norm(after - before, axis=1) * 10.0
        _require(
            not np.any(motion[locked])
            and not np.any(motion[fixed])
            and abs(motion[tip] - lift) < 0.001
            and motion.max() <= lift + 0.001,
            "Changed protected lip or unexpected corner displacement",
        )
        for label, pair in (("fit", contacts), ("withheld", withheld)):
            a, b = _gap(before, pair), _gap(after, pair)
            drift = float(np.max(abs(a - b)))
            opened = int(np.sum((a <= 0) & (b > 0)))
            _require(opened == 0 and drift <= 0.001, "Seal changed on " + label + " probes")
            checks[label] = dict(
                count=len(a), maximum_gap_change_mm=drift, new_open=opened, minimum_gap_mm=float(b.min())
            )
        checks.update(
            lift_mm=lift,
            moved=int(np.sum(motion > 0)),
            upper_moved=int(np.sum(motion[upper] > 0)),
            upper_max_distance_mm=float(distance[upper[motion[upper] > 0]].max()),
            protected_motion_mm=float(motion[fixed].max()),
        )
        steps.append(checks)
    return test, dict(
        steps=steps,
        upper_points=len(upper),
        intersection_endpoints=len(extra[0]),
        selected=False,
        reverse="Restore the original component mesh and leader",
    )


def windows(reference, control, *, projected=None, expected=9):
    """Preserve every source x control residual, including disagreeing windows.

    A projected displacement in calibrated pixels can be proposed only where
    it helps every paired source observation. The input key names are free.
    """
    import numpy as np

    keys = set(reference)
    _require(keys and keys == set(control) and expected >= 2, "Unpaired detector channels")
    projected = {} if projected is None else projected
    _require(set(projected) <= keys, "Missing projected channel")
    evidence = {}
    for channel in sorted(keys):
        a, b = np.asarray(reference[channel], float), np.asarray(control[channel], float)
        _require(
            a.shape == b.shape == (expected,) and np.isfinite(a).all() and np.isfinite(b).all(),
            "Missing or non-finite detector windows",
        )
        residual = b[:, None] - a[None, :]
        lo, hi = float(residual.min()), float(residual.max())
        row = dict(
            errors=residual.tolist(),
            limits=[lo, hi],
            pairs=int(residual.size),
            below=int((residual < 0).sum()),
            above=int((residual > 0).sum()),
            change_interval=[0.0, -2.0 * hi] if hi < 0 else [-2.0 * lo, 0.0] if lo > 0 else None,
        )
        if channel in projected:
            d = float(projected[channel])
            _require(np.isfinite(d), "Invalid projection")
            gain = np.abs(residual) - np.abs(residual + d)
            row.update(minimum_gain=float(gain.min()), improves_all=bool(np.all(gain > 0.0)))
        evidence[channel] = row
    return evidence


def lift_supported(windows_by_view, projected, noise):
    """Require each independent corner anchor to clear twice its own repeat uncertainty."""
    import numpy as np

    _require(projected and set(windows_by_view) == set(projected) == set(noise), "Missing corner view")
    tests = {}
    for key, bounds in windows_by_view.items():
        err = np.asarray(bounds, float)
        shift = np.asarray(projected[key], float)
        eps = float(noise[key])
        _require(
            err.size
            and shift.ndim == 1
            and shift.size >= 2
            and np.isfinite(err).all()
            and np.isfinite(shift).all()
            and np.isfinite(eps)
            and eps > 0.0,
            "Missing corner checks",
        )
        gain = np.abs(err.ravel()[None, :]) - np.abs(err.ravel()[None, :] + shift[:, None])
        tests[key] = dict(
            shifts=shift.tolist(),
            minimum_gain=gain.min(1).tolist(),
            noise=eps,
            passed=bool((shift > 0.0).all() and (gain > 2.0 * eps).all()),
        )
    return dict(
        views=tests,
        eligible_for_native=all(v["passed"] for v in tests.values()),
        native_verified=False,
        selected=False,
    )


def strand_tint(points, role, upper, middle, lower, linear_gain, *, group):
    """Bake only observed lower-lock strands. Protect tips above their last protected hit.

    The masks mark both knots of each segment that intersects a sampling
    box. Fade by physical distance so the tint follows a curved guide.
    The returned RGB field adds gain above unity in the hair material.
    """
    import numpy as np

    xyz = np.asarray(points)
    role = np.asarray(role)
    masks = upper, middle, lower = tuple(np.asarray(x) for x in (upper, middle, lower))
    gain = np.asarray(linear_gain, float)
    _require(
        xyz.ndim == 3
        and xyz.shape[2] == 3
        and xyz.shape[1] >= 2
        and np.isfinite(xyz).all()
        and role.shape == (len(xyz),)
        and all(m.dtype.kind == "b" and m.shape == xyz.shape[:2] and m.any() for m in masks)
        and gain.shape == (3,)
        and np.isfinite(gain).all()
        and np.all((gain >= 0.0) & (gain <= 1.0))
        and gain.any(),
        "Invalid strand calibration",
    )
    hits = middle | lower
    active = hits.any(1)
    _require(
        not hits[:, 0].any() and np.all(role[(hits | upper).any(1)] == group),
        "Root or unrelated groom inside the correction",
    )
    rgb = np.zeros_like(xyz, dtype="<f4")
    pts = xyz[active].astype(float)
    lengths = np.linalg.norm(np.diff(pts, axis=1), axis=2)
    arc = np.c_[np.zeros(len(pts)), np.cumsum(lengths, axis=1)]
    end = np.where(hits[active], arc, np.inf).min(1)
    # A missing upper hit is not permission to lighten the entire strand.
    # Limit the transition to the final centimetre before first support.
    start = np.maximum(np.where(upper[active], arc, 0.0).max(1), end - 1.0)
    _require(np.all(end > start), "Insufficient unprotected length before lock")
    w = _smooth((arc - start[:, None]) / (end - start)[:, None])
    rgb[active] = w[..., None] * gain
    _require(
        not rgb[:, 0].any()
        and not rgb[upper].any()
        and not rgb[~active].any()
        and np.allclose(rgb[hits], gain),
        "Tint leaked past protected knots",
    )
    return rgb, dict(
        curves=int(active.sum()),
        protected_upper=int(upper.sum()),
        protected_roots=len(rgb),
        linear_gain=gain.tolist(),
        selected=False,
    )


def lower_edge(patch, columns, *, station=40):
    """Keep aperture shadow picks apart from the lower geometric boundary.

    Return competing ridges as well as a hold when a peak is weak, near
    the boundary of the search strip, or has no supported opposite flank.
    Never substitute a dark groove for a confidently measured columella.
    """
    import numpy as np
    from scipy.signal import find_peaks

    image = np.asarray(patch, float)
    _require(
        image.ndim == 2
        and np.isfinite(image).all()
        and "center" in columns
        and 8 <= station < image.shape[0] - 5,
        "Invalid nasal strip",
    )
    outputs = {}
    for name, x in columns.items():
        _require(isinstance(x, (int, np.integer)) and 0 <= x < image.shape[1], "Invalid nasal column")
        signal = image[:, x]
        gradient = np.gradient(signal)
        peaks = find_peaks(-gradient, prominence=0.4)[0]
        peaks = peaks[peaks < station + 4]
        candidates = []
        for i in peaks:
            right = np.arange(i + 2, min(len(signal) - 1, i + 25))
            tail = int(right[np.argmax(gradient[right])])
            amplitude = (
                min(signal[i - 2] if i >= 2 else signal[0], signal[tail + 1]) - signal[i : tail + 1].min()
            )
            valid = bool(
                i > 2
                and i < station + 2
                and gradient[i] < -1.0
                and gradient[tail] > 1.0
                and amplitude >= (10.0 if name == "center" else 7.0)
            )
            candidates.append(
                dict(
                    y=int(i) - station,
                    depth=float(amplitude),
                    slope=float(gradient[i]),
                    recovery=tail - station,
                    valid=valid,
                )
            )
        good = [v for v in candidates if v["valid"]]
        outputs[name] = dict(candidates=candidates, y=good[0]["y"] if len(good) == 1 else None)
    middle = outputs["center"]["y"]
    for row in outputs.values():
        row["drop"] = None if middle is None or row["y"] is None else middle - row["y"]
    return outputs
