"""Identify supported facial joints and bound the reach of a profile surface solve.

The reach is an optimistic outer envelope, not a promise of an attainable fit.
It preserves the primary rays and locked vertices but relaxes coupling between
neighbouring vertices, intersections and strain. Keep the actual surface,
release and photographic checks independent of this diagnostic.
"""

import itertools
import numpy as np
from scipy.sparse import csc_matrix

if __package__:
    from . import portrait_profile_shape as shape
else:
    import portrait_profile_shape as shape


def joint_roles(names, parents, positions_cm, skin, *, origin_cm=10.0):
    """Classify joints on one measured LOD including propagation to weighted descendants.

    parents are indices with self, None or -1 as root. skin is a dense or sparse
    vertex-by-joint matrix. A near-origin location alone cannot rule out a joint.
    """
    names = list(names)
    n = len(names)
    xyz = shape.fit._array(positions_cm, (n, 3))
    weights = csc_matrix(skin, dtype=float, copy=True)
    weights.eliminate_zeros()
    weights.sum_duplicates()
    if (
        not n
        or len(set(names)) != n
        or len(parents) != n
        or weights.shape[1] != n
        or not np.isfinite(origin_cm)
        or origin_cm <= 0
        or not weights.nnz
        or not np.isfinite(weights.data).all()
        or np.any(weights.data < 0)
    ):
        raise ValueError("Invalid skin or joint registration")
    children = [[] for _ in names]
    roots = []
    for i, p in enumerate(parents):
        if p is None:
            p = -1
        if not isinstance(p, (int, np.integer)) or p < -1 or p >= n:
            raise ValueError("Invalid parent")
        if p == -1 or p == i:
            roots.append(i)
        else:
            children[p].append(i)
    order = list(roots)
    for i in order:
        order.extend(children[i])
    if len(order) != n:
        raise ValueError("Cyclic skeleton")
    direct = np.diff(weights.indptr)
    active = np.zeros(n, dtype=bool)
    rows = {}
    for i in reversed(order):
        descendant = any(active[j] for j in children[i])
        active[i] = direct[i] > 0 or descendant
        distance = float(np.linalg.norm(xyz[i]))
        if direct[i]:
            role = "weighted"
        elif descendant:
            role = "ancestor"
        else:
            role = "placeholder" if distance < origin_cm else "unweighted"
        rows[names[i]] = dict(
            role=role,
            distance_cm=distance,
            vertices=int(direct[i]),
            weighted_descendant=descendant,
            can_move_skin=bool(active[i]),
        )
    return rows


def _cap(view, vector, limit_px):
    """Exact perspective limit for positive motion along each given bind-space ray."""
    camera = view["camera"]
    axes = shape.fit._axes(camera)
    p = (view["xyz"] - np.asarray(camera["at"])) @ axes.T
    d = shape._effect(view, vector) @ axes.T
    z = p[:, 2]
    if np.any(z <= 0) or not np.isfinite(camera["focal"]) or camera["focal"] <= 0:
        raise ValueError("Invalid perspective registration")
    # ||uv(t)-uv(0)|| = speed * t / (1 + t * dz / z)
    speed = (
        camera["focal"] * np.linalg.norm(d[:, :2] - p[:, :2] * (d[:, 2] / z)[:, None], axis=1) / z
    )
    coefficient = speed - limit_px * d[:, 2] / z
    return np.divide(limit_px, coefficient, out=np.full_like(z, np.inf), where=coefficient > 0)


def _at_row(triangles, y, direction):
    """Extreme x on a horizontal section of the convex hull of each triangle's endpoints."""
    x, v = triangles.transpose(2, 0, 1)
    hits = (v.min(axis=1) <= y) & (v.max(axis=1) >= y)
    if not hits.any():
        raise ValueError("Profile row does not intersect the surface")
    x = x[hits] * direction
    v = v[hits]
    a, b = np.array(list(itertools.combinations(range(v.shape[1]), 2))).T
    dv = v[:, b] - v[:, a]
    t = np.divide(y - v[:, a], dv, out=np.full_like(dv, -1.0), where=dv != 0)
    xhit = np.where((t >= 0) & (t <= 1), x[:, a] + t * (x[:, b] - x[:, a]), -np.inf)
    # Include horizontal edges and isolated vertices exactly on the row.
    return float(max(xhit.max(), np.where(v == y, x, -np.inf).max()))


def swept_profile(
    triangles, fixed, views, stations, *, width, maximum_cm, support_px, side="right"
):
    """Bound outward profile correction for the primary-ray solver, by station.

    Camera coordinates use the native 1024 gate. support_px limits Euclidean
    motion there. Each station supplies y_px and reference_px on the width gate.
    side describes the visible edge in image coordinates, independent of anatomy.
    """
    if (
        not {"primary", "profile", "support", "oblique"} <= set(views)
        or side not in ("left", "right")
        or not stations
        or not len(fixed)
        or not 0 < maximum_cm <= 0.45
        or not 0 < support_px <= 6.0
        or not np.isfinite(width)
        or width <= 0
    ):
        raise ValueError("Missing or invalid projected constraints")
    n = len(views["primary"]["xyz"])
    tri = shape.fit._indices(triangles, n)
    if not len(tri) or tri.shape != (len(tri), 3):
        raise ValueError("Expected triangle indices")
    locked = np.zeros(n, dtype=bool)
    locked[shape.fit._indices(fixed, n)] = True
    for name, view in views.items():
        if view["camera"]["role"] != name:
            raise ValueError("Mismatched camera")
        shape.fit._array(view["xyz"], (n, 3))
        shape.fit._array(view["linear"], (n, 3, 3))
        shape.fit.project(view["xyz"], view["camera"])
        if name != "profile":
            locked |= shape.contour(tri, view)
    rays = shape._rays(views["primary"], np.flatnonzero(~locked))
    profile = views["profile"]

    def project(delta):
        xyz = profile["xyz"] + shape._effect(profile, delta)
        return shape.fit.project(xyz, profile["camera"])[tri] * width / 1024.0

    endpoints = []
    # Admit both directions even when the solver only needs one. Perspective
    # maps each allowed segment to a line segment if both depths are positive.
    for direction in (rays, -rays):
        step = np.full(n, maximum_cm, dtype=float)
        for name, view in views.items():
            if name in ("profile", "primary"):
                continue
            step = np.minimum(step, _cap(view, direction, support_px))
        endpoints.append(project(direction * step[:, None]))
    base = project(np.zeros_like(rays))
    swept = np.concatenate(endpoints, axis=1)
    sign = 1 if side == "right" else -1
    rows = {}
    for key, station in stations.items():
        y, target = shape.fit._array([station["y_px"], station["reference_px"]])
        if not (0 <= y < width and 0 <= target < width):
            raise ValueError("Station outside registered gate")
        before = _at_row(base, y, sign)
        furthest = _at_row(swept, y, sign)
        required = float(sign * target - before)
        if required < 0:
            raise ValueError("An inward fit needs a separate bound")
        reach = max(0.0, furthest - before)
        rows[key] = dict(
            y_px=float(y),
            reference_px=float(target),
            current_px=sign * before,
            bound_px=sign * furthest,
            required_px=required,
            maximum_gain_px=min(required, reach),
            minimum_residual_px=max(0.0, required - reach),
        )
    return dict(
        status="upper_bound",
        side=side,
        width=width,
        maximum_cm=maximum_cm,
        support_px_1024=support_px,
        locked=int(locked.sum()),
        stations=rows,
        selected=False,
    )
