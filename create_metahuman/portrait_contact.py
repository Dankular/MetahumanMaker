"""Reorient an existing jaw trial toward a missed profile contact.

The measured contour normal is in the image plane of the original camera.
Only joints carrying the missed edge can turn. Step lengths, frozen controls,
the skin gradient and both expression checks are preserved.
"""

import numpy as np

if __package__:
    from . import portrait_jaw as jaw
else:
    import portrait_jaw as jaw


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def reorient(*, camera, posed, neutral, triangles, weights, current, proposed, fixed, station):
    """Return absolute per-view world offsets in centimetres, pending native validation."""
    data = jaw.fit
    xyz = data._array(posed)
    n = len(xyz)
    tri = data._indices(triangles, n)
    rest = data._array(neutral, (n, 3))
    w = data._array(weights)
    lock = data._indices(fixed, n)
    _check(
        camera["role"] == "profile"
        and xyz.shape == (n, 3)
        and tri.shape == (len(tri), 3)
        and len(tri) > 0
        and len(lock) > 0
        and w.ndim == 2
        and w.shape[0] == n
        and np.all(w >= 0)
        and np.all(w.sum(1) <= 1.00001),
        "Expected a posed profile with a fixed neck",
    )
    a = data._array(current, (w.shape[1], 3))
    b = data._array(proposed, a.shape)
    step = b - a
    lengths = np.linalg.norm(step, axis=1)
    _check(
        np.max(lengths) <= 0.240001
        and all(np.max(np.linalg.norm(d, axis=1)) <= 0.450001 for d in (a, b))
        and np.max(np.abs(w[lock] @ step)) <= 1e-10,
        "Invalid prior trial",
    )
    i, j = data._indices(station["edge"], n)
    t, error = data._array([station["material_fraction"], station["error_px"]], (2,))
    _check(
        0.0 <= t <= 1.0 and abs(error) > 0.25 and np.any((tri == i).any(1) & (tri == j).any(1)),
        "Unresolved or unsupported edge",
    )
    right, down, ahead = data._axes(camera)
    direction = -np.sign(error)
    _check(np.all((xyz - camera["at"]) @ ahead > 0) and camera["focal"] > 0, "Invisible contact")
    pixels = data.project(xyz[[i, j]], camera)
    dx, dy = pixels[1] - pixels[0]
    _check(abs(dy) > 1e-5 and abs(dx / dy) <= 2.0, "Unstable horizontal crossing")
    normal = direction * (right - dx / dy * down)
    normal = normal / np.linalg.norm(normal)
    row = (1.0 - t) * w[i] + t * w[j]
    select = (row > 0) & (lengths > 1e-9)
    _check(select.any() and np.all(step[select] @ normal > 0), "Missing agreeing skin controls")
    turned = b.copy()
    turned[select] = a[select] + lengths[select, None] * normal
    _check(
        np.linalg.norm(turned, axis=1).max() <= 0.450001 and row @ ((turned - b) @ normal) > 1e-7,
        "No safe directional gain",
    )
    before = w @ a
    trial = w @ turned
    checks = {
        name: jaw.surface_check(frame, tri, before, trial, lock)
        for name, frame in (("posed", xyz), ("neutral", rest))
    }
    _check(all(q["passed"] for q in checks.values()), "Reoriented pose violates surface guards")
    return dict(
        status="trial_only",
        absolute=True,
        offsets=turned.tolist(),
        checks=checks,
        controls=np.flatnonzero(select).tolist(),
        normal=normal.tolist(),
        maximum_step_mm=float(10 * lengths.max()),
        shared=False,
        applied=False,
    )
