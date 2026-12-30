"""Fit an oblique jaw transition only when depth and the visible trough agree.

Visible surface depth uses perspective-correct interpolation in the registered
camera. A missing trough, an ambiguous depth peak or a flat surface is a hold.
This layer is local to the pose and returns centimetres, never DNA changes.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

if __package__:
    from . import portrait_jaw as jaw
else:
    import portrait_jaw as jaw


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _peak(x, y, projected, depths, triangles):
    """Return one visible depth rise and its material coordinates in a 400px gate."""
    offset = np.linspace(-10.0, 10.0, 401)
    queries = np.column_stack((np.full_like(offset, x), y + offset))
    vertices = projected[triangles]
    keep = (vertices.min(1) <= queries.max(0)).all(1) & (vertices.max(1) >= queries.min(0)).all(1)
    faces = triangles[keep]
    uv = vertices[keep]
    M = (uv[:, 1:] - uv[:, :1]).transpose(0, 2, 1)
    good = abs(np.linalg.det(M)) > 1.0e-10
    _check(good.any(), "No material behind the scan")
    faces = faces[good]
    coeff = (np.linalg.inv(M[good]) @ (queries.T[None] - uv[good, :1].transpose(0, 2, 1))).transpose(
        2, 0, 1
    )
    weights = np.concatenate([1.0 - coeff.sum(2, keepdims=True), coeff], axis=2)
    inv_z = weights / depths[faces]
    visible = np.where(weights.min(2) >= -1.0e-8, inv_z.sum(2), 0.0)
    best = np.argmax(visible, axis=1)
    full = visible[np.arange(len(offset)), best]
    _check(np.all(full > 0.0), "Fold overlaps an exterior boundary")
    slope = np.gradient(gaussian_filter1d(1.0 / full, 10), 0.05)
    peaks = find_peaks(slope, prominence=0.05)[0]
    _check(len(peaks) == 1 and slope[peaks[0]] > 0.12, "No unique geometric fold")
    i = peaks[0]
    return dict(
        y=float(y + offset[i]),
        depth_cm=float(1.0 / full[i]),
        slope=float(slope[i]),
        face=faces[best[i]].tolist(),
        weights=(inv_z[i, best[i]] / full[i]).tolist(),
    )


def scan(camera, posed, triangles, stations):
    """Stations are [x, observed y, reference y, noise] in the same 400px gate."""
    data = jaw.fit
    xyz = data._array(posed)
    tri = data._indices(triangles, len(xyz))
    rows = data._array(stations)
    _check(
        camera["role"] == "oblique"
        and camera["focal"] > 0
        and xyz.shape == (len(xyz), 3)
        and tri.shape == (len(tri), 3)
        and len(tri) > 0
        and rows.shape == (len(rows), 4)
        and len(rows) > 0
        and np.all(rows[:, 3] >= 0.25),
        "Wrong fold registration",
    )
    uv = data.project(xyz, camera) * 400.0 / 1024.0
    z = (xyz - camera["at"]) @ data._axes(camera)[2]
    _check(np.all(z > 0.0), "Behind the gate")
    return [_peak(x, y, uv, z, tri) for x, y, _, _ in rows]


def fit(*, camera, posed, neutral, triangles, stations, weights, fixed, current, prior, mutable):
    """Address neighbouring visible peaks without changing preceding chin offsets."""
    data = jaw.fit
    rows = data._array(stations)
    xyz = data._array(posed)
    n = len(xyz)
    rest = data._array(neutral, (n, 3))
    tri = data._indices(triangles, n)
    traces = scan(camera, xyz, tri, rows)
    depth_y = np.array([v["y"] for v in traces])
    x, y, target, noise = rows.T
    _check(
        len(x) >= 4
        and (np.all(np.diff(x) > 0.0) or np.all(np.diff(x) < 0.0))
        and np.max(np.abs(depth_y - y)) <= 1.0,
        "Visible trough does not follow surface",
    )
    drivers = np.flatnonzero(
        (abs(target - y) > np.maximum(2.0, 3.0 * noise)) & ((target - y) * (target - depth_y) > 0.0)
    )
    _check(
        len(drivers) >= 2
        and np.all(np.diff(drivers) == 1)
        and np.all(np.sign(target[drivers] - y[drivers]) == np.sign(target[drivers[0]] - y[drivers[0]])),
        "Need adjacent agreeing contacts",
    )
    w = data._array(weights)
    lock = data._indices(fixed, n)
    _check(
        w.ndim == 2
        and w.shape[0] == n
        and len(lock) > 0
        and np.all(w >= 0.0)
        and np.all(w.sum(1) <= 1.00001),
        "Unregistered control weights",
    )
    start = data._array(current, (w.shape[1], 3))
    result = data._array(prior, start.shape).copy()
    mutable = np.asarray(mutable)
    _check(
        mutable.dtype == bool
        and mutable.shape == (w.shape[1],)
        and np.all(np.linalg.norm(start, axis=1) <= 0.450001)
        and np.all(np.linalg.norm(result, axis=1) <= 0.450001)
        and np.all(np.linalg.norm(result - start, axis=1) <= 0.150001),
        "Unbounded oblique trial",
    )
    can_move = mutable & ~np.any(w[lock] > 0, axis=0) & ~np.any((start != 0.0) | (result != 0.0), axis=1)
    right, down, _ = data._axes(camera)
    dx_dy = np.gradient(depth_y, x)
    selected = {}
    envelope = np.zeros(w.shape[1])
    for i in drivers:
        s = traces[i]
        response = np.array(s["weights"]) @ w[s["face"]]
        supported = can_move & (response >= 0.05)
        _check(supported.any(), "No unfrozen controls on the observed fold")
        # A joint can see several peaks. Use its strongest measured tissue support.
        for j in np.flatnonzero(supported & (response > envelope)):
            normal = np.sign(target[i] - y[i]) * (down - dx_dy[i] * right)
            result[j] = 0.15 * normal / np.linalg.norm(normal)
            selected[int(j)] = int(i)
            envelope[j] = response[j]
    before = w @ start
    after = w @ result
    checks = {}
    for name, points in (("posed", xyz), ("neutral", rest)):
        checks[name] = jaw.surface_check(points, tri, before, after, lock)
        _check(checks[name]["passed"], "Fold violates surface or collar")
    final = scan(camera, xyz + after - before, tri, rows)
    gain = abs(target - depth_y) - abs(target - np.array([v["y"] for v in final]))
    _check(np.all(gain >= -0.20) and np.all(gain[drivers] > 0.25), "Did not preserve adjacent peaks")
    return dict(
        status="trial_only",
        absolute=True,
        offsets=result.tolist(),
        checks=checks,
        controls=sorted(selected),
        drivers=drivers.tolist(),
        support=traces,
        forecast=final,
        gain_px=gain.tolist(),
        shared=False,
        applied=False,
    )
