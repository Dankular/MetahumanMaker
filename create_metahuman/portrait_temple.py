"""Refit the visible edge of a temple lock to one person's primary hair matte.

Coordinates are roll-corrected outer-canthus spans. Each station is independent.
The width and position of the donor's visible envelope are inferred at exact
segment crossings. Back-facing tests remain native image checks.
"""
import numpy as np

if __package__:
    from .portrait_fit import project
else:
    from portrait_fit import project


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _array(x, shape):
    a = np.asarray(x, dtype=float)
    _check(a.shape == shape and np.isfinite(a).all(), "Bad lock or camera data")
    return a


def _frame(v):
    eye = _array(v["outer"], (2, 2))
    span = eye[1] - eye[0]
    _check(v["side"] in ("R", "L") and np.linalg.norm(span) >= 30, "Missing eye span")
    basis = np.stack([(-1 if v["side"] == "R" else 1) * span, span[::-1] * [-1, 1]])
    return eye.mean(0), basis


def projected(cloud, view):
    center, basis = _frame(view)
    p = project(cloud.reshape(-1, 3), view["camera"]).reshape(*cloud.shape[:2], 2)
    return (p - center) @ np.linalg.inv(basis)


def bands(xy, levels):
    """Interpolate complete segments. Never round a crossing to the earlier knot."""
    result = []
    for y in levels:
        i, j = np.where((xy[:, :-1, 1] <= y) & (xy[:, 1:, 1] > y))
        start = xy[i, j]
        d = xy[i, j + 1] - start
        x = start[:, 0] + d[:, 0] * ((y - start[:, 1]) / d[:, 1])
        q = np.percentile(x, [8, 50, 92]) if len(x) >= 12 else None
        result.append(dict(level=float(y), count=len(x), x=None if q is None else q.tolist()))
    return result


def _smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _bend(curves):
    d = np.diff(curves.astype(float), axis=1)
    length = np.linalg.norm(d, axis=2)
    unit = d / np.maximum(length[..., None], 1e-10)
    adjacent = (unit[:, :-1] * unit[:, 1:]).sum(2)
    angle = np.degrees(np.arccos(np.clip(adjacent, -1, 1))).max(1)
    return angle, length


def _blocked(xy, margin):
    """Detect continuous segment contact, including a segment with both ends outside."""
    a = xy[:, :-1].copy()
    a[..., 0] -= 0.37
    d = np.diff(xy, axis=1)
    scale = np.array([0.13 + margin, 0.065 + margin])
    a /= scale
    d /= scale
    ratio = -(a * d).sum(2) / np.maximum(1e-10, (d * d).sum(2))
    closest = a + d * np.clip(ratio[..., None], 0, 1)
    return (np.square(closest).sum(2) <= 1).any(1)


def _target(ref, xy):
    levels = _array([r["level"] for r in ref], (len(ref),))
    target = _array([r["reference"] for r in ref], (len(ref), 3))
    _check(len(ref) >= 5 and np.all(np.diff(levels) > 0) and np.all(np.diff(target) > 0)
           and np.all((target > 0) & (target < 2)), "Unusable or unordered hair envelope")
    current = bands(xy, levels)
    ok = [i for i, row in enumerate(current) if row["x"] is not None]
    _check(len(ok) >= 5, "Not enough strands at the measured levels")
    here = np.array([current[i]["x"] for i in ok])
    _check((np.diff(here) > 1e-5).all(), "Collapsed hair envelope")
    return levels[ok], target[ok], here, current


def _warp(xy, levels, target, original, limit):
    from scipy.interpolate import PchipInterpolator

    y = np.clip(xy[..., 1], levels[0], levels[-1])
    q = PchipInterpolator(levels, original)(y)
    delta = PchipInterpolator(levels, np.clip(target - original, -limit, limit))(y)
    # Interpolate the residual on each side of the median separately. Use the
    # edge residual for flyaways, so the outside fibres still have distinct ends.
    x = xy[..., 0]
    part = [np.clip((x - q[..., j]) / np.maximum(q[..., j + 1] - q[..., j], 1e-5), 0, 1)
            for j in (0, 1)]
    return delta[..., 0] + (part[0] * (delta[..., 1] - delta[..., 0])
                            + part[1] * (delta[..., 2] - delta[..., 1]))


def refit(curves, primary, support, ref, *, collisions, strength=1.0, limit=0.11, max_bend=38.0):
    """Shift the existing guides across the camera plane while preserving depth and roots.

    The host supplies segment-level collision tests against the actual donor mesh.
    A strand that cannot move safely keeps its original path and width.
    """
    from scipy.ndimage import gaussian_filter1d

    _check(len(curves.shape) == 3 and curves.shape[0] >= 12 and curves.shape[1] >= 5,
           "Insufficient donor strands")
    _check(0 < strength <= 1.5 and 0 < limit <= 0.18 and 0 < max_bend <= 45, "Bad warp limits")
    _check(primary["role"] == "primary" and support and callable(collisions)
           and len({v["role"] for v in [primary, *support]}) == len(support) + 1
           and all(v["side"] == primary["side"] for v in support),
           "Require an independent registered supporting view of the same side")
    count, knots = curves.shape[:2]
    base = _array(curves, (count, knots, 3))
    xy = projected(base, primary)
    levels, target, original, before = _target(ref, xy)
    proposal = _warp(xy, levels, target, original, limit)
    _, basis = _frame(primary)
    cam = primary["camera"]
    depth = (base - cam["at"]) @ cam["ahead"]
    move = basis[0] @ np.array([cam["right"], cam["down"]])
    # Normalize by arc length. Protect the entry tangent as well as root position.
    _, seg = _bend(base)
    _check(np.all(seg > 1e-6), "Collapsed donor segment")
    lengths = seg.sum(1)
    t = np.cumsum(np.c_[np.zeros(count), seg], axis=1) / lengths[:, None]
    w = _smooth((t - t[:, 1, None]) / 0.30)
    step = (gaussian_filter1d(proposal, 1.5, axis=1, mode="nearest")
            * strength * w * depth / cam["focal"])
    offset = step[..., None] * move
    guards = [(v, _blocked(projected(base, v), 0.04)) for v in [primary, *support]]
    result = base.astype("<f4")
    gains = np.zeros(count)
    reasons = []
    for gain in (1.0, 0.67, 0.33):
        idx = np.flatnonzero(gains == 0)
        if not len(idx):
            break
        trial = (base[idx] + gain * offset[idx]).astype("<f4")
        bends, distance = _bend(trial)
        ratio = distance.sum(1) / lengths[idx]
        unsafe = ((bends > max_bend) | (distance.min(1) < 1e-4)
                  | (ratio < 0.85) | (ratio > 1.18))
        eyes = np.zeros(len(idx), dtype=bool)
        for v, was in guards:
            eyes |= _blocked(projected(trial, v), 0.04) & ~was[idx]
        hits = np.asarray(collisions(trial))
        _check(hits.shape == (len(idx),) and hits.dtype == bool, "Invalid collision test")
        ok = ~(unsafe | eyes | hits)
        result[idx[ok]] = trial[ok]
        gains[idx[ok]] = gain
        reasons.append(dict(gain=gain, tested=len(idx), contacts=int(hits.sum()),
                            bend_or_length=int(unsafe.sum()), eye=int(eyes.sum()), moved=int(ok.sum())))
    _check(np.array_equal(result[:, :2], base[:, :2].astype("<f4")), "Root or tangent drift")
    _check(not np.any(collisions(result)), "Donor or refitted lock intersects the skin")
    bends, _ = _bend(result)
    after = bands(projected(result, primary), [r["level"] for r in ref])
    return result, dict(before=before, after=after, count=count, points=knots,
                        unmoved=int((gains == 0).sum()), max_bend_deg=float(bends.max()),
                        steps=reasons, support=[v["role"] for v in support])
