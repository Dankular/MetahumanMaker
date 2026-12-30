"""Incremental, camera-scoped jaw depth fitting over a verified neutral and profile pose.

Controls translate in the camera-right direction. Solve against selected rows
only, reserving interleaved rows for independent checks in both expressions.
No controls are added to shared DNA. Displacements are world centimetres.
"""

import numpy as np
from scipy.optimize import linprog

if __package__:
    from . import portrait_jaw as jaw
else:
    import portrait_jaw as jaw


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _intervals(xyz, tri, prior, weights, direction):
    a, b, length = jaw._edges(tri, xyz - prior)
    diff = weights[b] - weights[a]
    keep = np.any(diff, axis=1)
    old = prior[b] - prior[a]
    squared = np.sum(old**2, axis=1)
    _check(np.all(squared <= (0.22 * length) ** 2), "Prior skin motion is outside budget")
    # Where the prior is near the guard, never permit a larger deformation.
    limit = np.maximum((0.218 * length) ** 2, squared)
    centre = old @ direction
    r = np.sqrt(np.maximum(0.0, limit - squared + centre**2))
    return np.vstack([diff[keep], -diff[keep]]), np.r_[(r - centre)[keep], (r + centre)[keep]]


def fit(*, camera, width, posed, neutral, triangles, weights, current, fixed, drivers, protect, mutable):
    """Return a single absolute proposal. No held-out target can affect this fit."""
    data = jaw.fit
    xyz = data._array(posed)
    n = len(xyz)
    tri = data._indices(triangles, n)
    rest = data._array(neutral, (n, 3))
    w = data._array(weights)
    _check(
        camera["role"] == "profile"
        and np.isfinite(width)
        and width > 0
        and xyz.shape == (n, 3)
        and tri.shape == (len(tri), 3)
        and len(tri) > 0
        and w.ndim == 2
        and w.shape[0] == n
        and len(fixed) > 0
        and len(protect) > 0
        and np.all(w >= 0)
        and np.all(w.sum(1) <= 1.00001),
        "Unsupported jaw inputs",
    )
    current = data._array(current, (w.shape[1], 3))
    _check(np.all(np.linalg.norm(current, axis=1) <= 0.450001), "Unbounded prior offsets")
    axis = data._axes(camera)
    direction = axis[0]
    depth = (xyz - camera["at"]) @ axis[2]
    _check(np.all(depth > 0) and camera["focal"] > 0, "Invalid camera depth")
    _check(len(drivers) >= 3, "Need multiple measured rows")
    sign = np.sign(-float(drivers[0]["error_px"]))
    direction = sign * direction
    base = w @ current
    fixed = data._indices(fixed, n)
    mutable = np.asarray(mutable)
    _check(mutable.dtype == bool and mutable.shape == (w.shape[1],), "Missing control authorization")
    keep = mutable & ~np.any(w[fixed] > 0, axis=0)
    _check(keep.any(), "No unprotected controls")
    constraints = []
    limits = []
    for frame in (xyz, rest):
        a, b = _intervals(frame, tri, base, w[:, keep], direction)
        constraints.append(a)
        limits.append(b)

    def movement(row):
        i, j = data._indices(row["edge"], n)
        f = float(row["material_fraction"])
        _check(np.isfinite(f) and 0.0 <= f <= 1.0, "Invalid material sample")
        d = depth[i] * (1.0 - f) + depth[j] * f
        return ((1.0 - f) * w[i, keep] + f * w[j, keep]) * width * camera["focal"] / (1024.0 * d)

    gains = np.array([movement(row) for row in drivers])
    target = -sign * data._array([row["error_px"] for row in drivers], (len(drivers),))
    _check(np.all(target > 0.25) and np.all(gains.max(1) > 0), "Unsupported or contradictory silhouette")
    protection = np.array([movement(row) for row in protect])
    cap = data._array([row["limit_px"] for row in protect], (len(protect),))
    _check(np.all((cap >= 0) & (cap <= 0.18)), "Invalid protection")
    before = current[keep]
    projected = before @ direction
    total = np.sqrt(np.maximum(0.0, 0.44999**2 - np.sum(before**2, axis=1) + projected**2)) - projected
    bounds = np.clip(total, 0.0, 0.24)
    result = linprog(
        0.004 - gains.sum(0),
        A_ub=np.vstack(constraints + [protection, gains]),
        b_ub=np.concatenate(limits + [cap, target]),
        bounds=[(0.0, x) for x in bounds],
    )
    _check(result.success and np.min(gains @ result.x) > 0.25, "No common resolvable movement")
    proposed = current.copy()
    proposed[keep] += result.x[:, None] * direction
    trial = w @ proposed
    checks = {
        key: jaw.surface_check(frame, tri, base, trial, fixed)
        for key, frame in (("posed", xyz), ("neutral", rest))
    }
    _check(all(q["passed"] for q in checks.values()), "Coupled jaw surface failed")
    return dict(
        status="trial_only",
        absolute=True,
        offsets=proposed.tolist(),
        maximum_step_mm=float(10.0 * result.x.max()),
        gains=(gains @ result.x).tolist(),
        checks=checks,
        shared=False,
        applied=False,
    )
