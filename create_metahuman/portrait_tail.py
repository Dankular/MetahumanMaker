"""Fit extra tapered fibres in one registered view without moving the skin.

The host intersects camera rays with the actual posed skin. The worker keeps
each donor's arc and taper, rebinds its root and chooses a bounded rotation in
the new tangent plane. Height units are 370 per outer-canthal span. A result
is valid for one camera and one anatomical side only.
"""

import numpy as np

if __package__:
    from .portrait_fit import project
    from .portrait_appearance import brow_infill
else:
    from portrait_fit import project
    from portrait_appearance import brow_infill


def _array(x, shape):
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Invalid projected hair data")
    return a


def chords(hair, camera, anchors):
    """Project the same fibres into two independently detected canthus frames."""
    if len(anchors) != 2 or not all(a["id"] for a in anchors) or anchors[0]["id"] == anchors[1]["id"]:
        raise ValueError("Need distinct registered exposures")
    xy = project(hair.reshape(-1, 3), camera).reshape(*hair.shape[:2], 2)
    result = []
    for a in anchors:
        matrix = _array(a["optical"], (2, 2))
        if abs(np.linalg.det(matrix)) < 1e-6:
            raise ValueError("Unresolved canthi")
        result.append((xy - _array(a["outer"], (2,))) @ np.linalg.inv(matrix))
    return np.array(result)


def roots(*, hair, sides, side, anchors, camera, target):
    """Request camera rays only where both controls show a low tail and crest."""
    sides = np.asarray(sides)
    if side not in ("R", "L") or sides.ndim != 1 or not np.isin(sides, ["L", "R"]).all():
        raise ValueError("Invalid anatomical side")
    hair = _array(hair, (len(sides), hair.shape[1], 3))
    target = _array(target, (2,))
    measured = _array([[a["heights"][name] for name in ("outer", "crest")] for a in anchors], (2, 2))
    if np.any(target - measured <= np.maximum(0.5, 2 * abs(measured[0] - measured[1]))):
        return dict(status="held", reason="No consistent deficit at both stations")
    t = chords(hair, camera, anchors)[0, :, 0, 0]
    ids = np.flatnonzero((sides == side) & (t >= -0.1) & (t <= 0.60))
    if len(ids) == 0:
        return dict(status="held", reason="No corresponding follicles")
    # Keep the donor distribution along the arch. Stagger the height within a
    # soft band so the added follicles do not form a hard, continuous line.
    h = np.interp(t[ids], [0.11, 0.38], target)
    h += np.clip(np.random.default_rng(42).normal(3.4, 3.8, len(ids)), -1.0, 8.0)
    a = anchors[0]
    uv = a["outer"] + np.column_stack((t[ids], h)) @ a["optical"]
    rays = (uv - 512.0) / camera["focal"] @ np.array([camera["right"], camera["down"]]) + camera["ahead"]
    return dict(status="intersect", side=side, ids=ids, uv=uv, rays=rays, target=target, measured=measured)


def _rotate(points, unit, cos, sin):
    axis = unit[:, None]
    dot = (points * axis).sum(2, keepdims=True)
    c, s = np.asarray(cos).reshape(-1, 1, 1), np.asarray(sin).reshape(-1, 1, 1)
    return points * c + np.cross(axis, points) * s + axis * dot * (1.0 - c)


def comb(plan, *, hair, original, roots_cm, normals, camera, anchors):
    """Parallel transport the donor, then choose the least intrusive feasible twist."""
    n = len(plan["ids"])
    donor = _array(hair, (n, hair.shape[1], 3))
    new = _array(roots_cm, (n, 3))
    normal = _array(normals, (n, 3))
    old = _array(original, (n, 3))
    if any(not np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6) for v in (normal, old)):
        raise ValueError("Non-unit surface normal")
    if np.max(abs(project(new, camera) - plan["uv"])) > 0.001:
        raise ValueError("Roots miss the requested skin contacts")
    move = np.linalg.norm(new - donor[:, 0], axis=1)
    cross = np.cross(old, normal)
    sine = np.linalg.norm(cross, axis=1)
    dot = np.sum(old * normal, axis=1)
    incidence = -np.sum(normal * plan["rays"], axis=1) / np.linalg.norm(plan["rays"], axis=1)
    invalid = (dot < np.sqrt(0.5)) | (move > 0.5) | (incidence <= 0.0)
    blocked = invalid | (incidence < 0.60)
    local = _rotate(donor - donor[:, :1], cross / np.maximum(sine[:, None], 1e-12), dot, sine)
    score = np.full(n, np.inf)
    result = np.empty_like(donor)
    angles = np.zeros(n)
    for angle in (0, 6, -6, 12, -12, 18, -18, 24, -24, 30, -30):
        a = np.radians(angle)
        hair = new[:, None] + _rotate(local, normal, np.cos(a), np.sin(a))
        cost = np.zeros(n)
        for j, q in enumerate(chords(hair, camera, anchors)):
            t, y = q[..., 0], q[..., 1]
            low = np.interp(t, [0.11, 0.38], plan["measured"][j])
            high = np.interp(t, [0.11, 0.38], plan["target"])
            outside = np.any((t < -0.08) | (t > 0.58) | (y <= low) | (y >= high + 10.0), axis=1)
            cost += 1e4 * outside + np.mean(abs(y - high), axis=1) + 0.1 * abs(angle)
        update = cost < score
        result[update], angles[update], score[update] = hair[update], angle, cost[update]
    return dict(blocked=blocked, invalid=invalid, points=result, degrees=angles, distance_mm=move * 10)


def occluded(proposal, hair, depth_cm=None):
    """Use first-hit depths for all knots, or the conservative angular proxy.

    Signed depth is the distance from a knot to the first camera-ray hit on
    the posed face. Positive means in front of skin. Reject missed rays,
    roots floating above skin and any strand that passes behind a nearer
    surface. Keep attachment and front-facing constraints on both routes.
    """
    if depth_cm is None:
        return proposal["blocked"].copy()
    depth = _array(depth_cm, hair.shape[:2])
    if np.max(np.linalg.norm(hair - proposal["points"], axis=2)) > 0.0001:
        raise ValueError("Visibility test uses another set of strands")
    return proposal["invalid"] | (abs(depth[:, 0]) > 1e-5) | (depth.min(axis=1) < -1e-5)


def screen(
    plan, proposal, *, hair, parent, widths, camera, anchors, collision, active_roots, depth_cm=None
):
    """Check all posed intersections and both registrations after float32 round-trip."""
    n = len(plan["ids"])
    parent = _array(parent, (n, 3))
    widths = _array(widths, (n, hair.shape[1]))
    if np.any(widths <= 0) or np.any(widths[:, 0] > 0.007) or np.any(widths[:, -1] > 0.15 * widths[:, 0]):
        raise ValueError("Keep the natural donor diameters and taper")
    if not {"source", "neutral", "mounted", "Blink", "Smile", "BrowsRaised", "BrowsLowered"} <= set(
        collision
    ):
        raise ValueError("Missing clearance state")
    blocked = occluded(proposal, hair, depth_cm)
    for mask in collision.values():
        if np.asarray(mask).shape != (n,) or np.asarray(mask).dtype != bool:
            raise ValueError("Expected a collision mask per strand")
        blocked |= mask
    occupied = _array(active_roots, (len(active_roots), 3))
    for root in occupied:
        blocked |= np.linalg.norm(parent - root, axis=1) < 0.013
    result = brow_infill(
        side=plan["side"],
        sides=np.full(n, plan["side"]),
        roots_cm=parent,
        traces=chords(hair, camera, anchors),
        target=plan["target"],
        measured=plan["measured"],
        blocked=blocked,
    )
    if result["status"] == "trial_only":
        ids = result["indices"]
        result.update(
            visibility="first hit" if depth_cm is not None else "angular proxy",
            donor=plan["ids"][ids].tolist(),
            degrees=proposal["degrees"][ids].tolist(),
            max_rebind_mm=float(proposal["distance_mm"][ids].max()),
            clearance={name: int(mask[ids].sum()) for name, mask in collision.items()},
            scope="camera only",
            shared=False,
            skin_mm=0.0,
        )
    return result


def evaluate(target, observations):
    """Test individual rays in frozen registrations. No voting between views or sides."""
    target = _array(target, (2,))
    if len(observations) != 2:
        raise ValueError("Two registrations required")
    result = []
    for item in observations:
        out = {}
        for i, k in enumerate(("outer", "crest", "inner")):
            a, b, c, d, e = item[k]
            if None in (a, b, c, d, e):
                out[k] = dict(passed=False, reason="unobserved")
                continue
            a, b, c, d, e = _array([a, b, c, d, e], (5,))
            noise = max(abs(a - b), abs(c - d))
            stable = abs(e - a) <= max(0.20, abs(a - b))
            if i == 2:
                gain = max(abs(x - y) for x in (a, b) for y in (c, d))
                passed = gain <= max(0.20, abs(a - b))
            else:
                gain = min(c, d) - max(a, b, e)
                passed = gain > max(0.5, 2.0 * noise) and max(c, d) <= target[i]
            out[k] = dict(
                passed=bool(passed and stable),
                restored=bool(stable),
                noise=float(noise),
                motion=float(gain),
            )
        result.append(out)
    return dict(
        stations=result, passed=all(t["passed"] for obs in result for t in obs.values()), applied=False
    )
