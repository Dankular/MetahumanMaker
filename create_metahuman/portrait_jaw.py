"""Camera-locked chin and jaw pose candidates for a previously fitted head.

The profile problem has a useful exact solution in one dimension per joint.
A displacement parallel to camera right preserves both projected Y and depth,
so a scanline intersects the same edges at the same fractions. Edge-gradient
balls reduce to scalar intervals. After solving, the caller must still check
which edge is visible and verify the actual native image. An oblique contour
has two axes and instead uses the existing general perspective solver.
"""

import numpy as np
from scipy.optimize import linprog

if __package__:
    from . import portrait_fit as fit
else:
    import portrait_fit as fit


def _hold(reason):
    return dict(status="hold", reason=reason)


def _edges(tri, xyz):
    pairs = tri[:, (0, 1, 1, 2, 2, 0)].reshape(-1, 2)
    a, b = np.unique(np.sort(pairs, axis=1), axis=0).T
    length = np.linalg.norm(xyz[b] - xyz[a], axis=1)
    if np.min(length) <= 1e-8:
        raise ValueError("Degenerate jaw edge")
    return a, b, length


def _lateral(camera, width, xyz, tri, w, start, free, stations, step, limit):
    axes = fit._axes(camera)
    targets = [s for s in stations if s["target"]]
    if not targets or not any(not s["target"] for s in stations):
        raise ValueError("Require both fitted and protected stations")
    sign = np.sign(-float(targets[0]["error_px"]) * targets[0]["ray"][0])
    direction = sign * axes[0]
    depth = (xyz - camera["at"]) @ axes[2]
    if np.any(depth <= 0) or not np.isfinite(camera["focal"]) or camera["focal"] <= 0:
        raise ValueError("Invalid profile camera")
    gain, target, limits, bounds = [], [], [], []
    for row in stations:
        u, v = fit._indices(row["edge"], len(xyz))
        fraction = float(row["fraction"])
        normal = fit._array(row["ray"], (2,))
        err = float(row["error_px"])
        if (
            not np.isfinite(err)
            or not 0 <= fraction <= 1
            or abs(normal[0]) != 1
            or normal[1] != 0
        ):
            raise ValueError("Profile supports horizontal rays only")
        # A screen-space fraction, including perspective at both endpoints.
        projected = (1 - fraction) * w[u, free] / depth[u] + fraction * w[
            v, free
        ] / depth[v]
        movement = projected * (width * camera["focal"] / 1024)
        aligned = -sign * normal[0] * np.sign(err)
        if row["target"]:
            if aligned <= 0 or not movement.any():
                return _hold("Conflicting profile direction or unsupported target")
            gain.append(movement)
            target.append(abs(err))
        else:
            # Even a tiny gain at one location cannot offset a loss elsewhere.
            limits.append(movement)
            cap = 3.0 if row["zone"] == "throat" else 0.18
            bounds.append(min(abs(err), cap) if aligned > 0 else 0.0)
    previous = w @ start
    a, b, length = _edges(tri, xyz - previous)
    dw = w[b][:, free] - w[a][:, free]
    active = dw.any(axis=1)
    diff = previous[b] - previous[a]
    if np.any(np.linalg.norm(diff[~active], axis=1) > limit * length[~active]):
        return _hold("Existing motion already exceeds the fixed skin budget")
    centre = -diff[active] @ direction
    r2 = (limit * length[active]) ** 2 - (diff[active] ** 2).sum(1) + centre**2
    if np.any(r2 < 0):
        return _hold("Prior offsets exhausted the local skin budget")
    radius = np.sqrt(r2)
    A = np.asarray(gain)
    matrix = np.vstack([dw[active], -dw[active], limits, A])
    rhs = np.r_[radius + centre, radius - centre, bounds, target]
    # Maximize the weakest station first. Only after protecting this minimum
    # can other stations draw on the remaining safe displacement budget.
    system = np.vstack(
        [np.c_[matrix, np.zeros(len(matrix))], np.c_[-A, np.ones(len(A))]]
    )
    weights = [(0.0, step)] * len(free)
    best = linprog(
        np.r_[np.zeros(len(free)), -1.0],
        A_ub=system,
        b_ub=np.r_[rhs, np.zeros(len(A))],
        bounds=weights + [(0.0, None)],
    )
    if not best.success or best.x[-1] < 0.25:
        return _hold("No common chin response above measurement precision")
    chosen = linprog(
        -A.sum(0),
        A_ub=np.vstack([matrix, -A]),
        b_ub=np.r_[rhs, np.full(len(A), -best.x[-1] + 1e-6)],
        bounds=weights,
    )
    if not chosen.success:
        return _hold("No reproducible joint solution")
    final = start.copy()
    final[free] += chosen.x[:, None] * direction
    return dict(status="projected", offsets=final, gain_px=(A @ chosen.x).tolist())


def correction(
    vertices,
    triangles,
    camera,
    width,
    controls,
    current,
    stations,
    *,
    fixed_vertices,
    step_cm=0.24,
    edge_limit=0.216,
):
    """Propose absolute world-space offsets in cm. Keep the approved throat frozen.

    Inputs include all prior controls. Weights must describe the full replacement
    map, with propagation to descendant joints already accounted for. A target
    is an independently measured edge, never a shadow trough or inferred neck.
    """
    names = list(controls)
    xyz = fit._array(vertices)
    tri = fit._indices(triangles, len(xyz))
    fixed = fit._indices(fixed_vertices, len(xyz))
    if (
        not names
        or not len(xyz)
        or xyz.shape != (len(xyz), 3)
        or not len(tri)
        or tri.shape != (len(tri), 3)
        or not len(fixed)
        or set(current) - set(names)
        or not 0 < step_cm <= 0.25
        or not 0 < edge_limit <= 0.22
        or not np.isfinite(width)
        or not width > 0
    ):
        raise ValueError("Invalid registered jaw inputs")
    w = fit._array([controls[k] for k in names], (len(names), len(xyz))).T
    start = fit._array([current.get(k, [0.0] * 3) for k in names], (len(names), 3))
    if (
        np.any(w < 0)
        or (w.sum(1) > 1.00001).any()
        or np.any(np.linalg.norm(start, axis=1) > 0.45)
    ):
        raise ValueError("Invalid registered jaw weights or prior controls")
    role = camera["role"]
    if role not in ("profile", "oblique"):
        raise ValueError("No jaw offset transfer to unsupported cameras")
    allowed = {"chin"} if role == "profile" else {"chin", "underchin"}
    if any(s["target"] and s["zone"] not in allowed for s in stations):
        raise ValueError("Only supported chin silhouettes may drive the fit")
    if not any(s["target"] for s in stations) or all(s["target"] for s in stations):
        return _hold("Need fitted and protected stations")
    if any(s["target"] and abs(float(s["error_px"])) <= 0.25 for s in stations):
        return _hold("Station within pixel uncertainty")
    if role == "profile":
        free = [
            i
            for i, k in enumerate(names)
            if k not in current and not np.any(w[fixed, i])
        ]
        if not free:
            return _hold("No independent chin support")
        trial = _lateral(
            camera, width, xyz, tri, w, start, free, stations, step_cm, edge_limit
        )
        if trial["status"] != "projected":
            return trial
        end = trial.pop("offsets")
    else:
        trial = fit.surface.profile_offsets(
            xyz,
            tri,
            camera,
            width,
            controls,
            current,
            stations,
            limits={k: 0.30 for k in names if k not in current},
            step_cm=step_cm,
            edge_limit=edge_limit,
            guard_px=0.02,
            fixed_vertices=fixed,
        )
        if trial["status"] != "projected":
            return trial
        result = trial.pop("joint_offsets")
        end = np.array([result[k] for k in names])
    change = end - start
    if (
        np.max(np.linalg.norm(change, axis=1)) > step_cm + 1e-7
        or np.max(np.abs(w[fixed] @ change)) > 1e-9
    ):
        return _hold("Incremental motion reached the neck or exceeded the local step")
    replacement = {k: v.tolist() for k, v in zip(names, end) if k in current or v.any()}
    return dict(
        status="projected",
        replacement=replacement,
        predicted_gain_px=trial["gain_px"],
        maximum_step_cm=float(np.linalg.norm(change, axis=1).max()),
        absolute=True,
        native_verified=False,
    )


def surface_check(vertices, triangles, prior, proposed, fixed_vertices):
    """Test full motion against the zero-offset surface for either expression."""
    xyz = fit._array(vertices)
    tri = fit._indices(triangles, len(xyz))
    old = fit._array(prior, xyz.shape)
    new = fit._array(proposed, xyz.shape)
    fixed = fit._indices(fixed_vertices, len(xyz))
    if (
        xyz.shape != (len(xyz), 3)
        or not len(fixed)
        or tri.shape != (len(tri), 3)
        or not len(tri)
    ):
        raise ValueError("Insufficient surface or neck evidence")
    rest = xyz - old
    a, b, length = _edges(tri, rest)

    def gradient(d):
        return float(np.max(np.linalg.norm(d[b] - d[a], axis=1) / length))

    def normals(x):
        p, q, r = x[tri].transpose(1, 0, 2)
        n = np.cross(q - p, r - p)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    guard = fit._mesh_guard(rest, new, tri)
    cosine = float((normals(rest) * normals(rest + new)).sum(1).min())
    collar = float(10 * np.linalg.norm((new - old)[fixed], axis=1).max())
    grad = gradient(new)
    passed = (
        guard["tested"]
        and not guard.get("blocked")
        and cosine > 0.92
        and grad <= 0.22
        and collar <= 1e-8
    )
    return dict(
        passed=bool(passed),
        guard=guard,
        before_gradient=gradient(old),
        gradient=grad,
        min_normal_cosine=cosine,
        collar_motion_mm=collar,
    )


def assess(role, captures, stations):
    """Test two native controls and two trials without trading off adjacent edges.

    All values are gate pixels on the same scan axis. Missing protected stations
    block a proposal too. A pass permits visual inspection, never adoption.
    """
    if role not in ("profile", "oblique") or not stations or len(captures) != 4:
        raise ValueError("Require one complete native jaw series")
    tests = {}
    drivers = []
    for label, obs in stations.items():
        if obs["target"]:
            drivers.append(label)
        row = dict(
            reference=obs["reference"],
            floor=max(0.25, float(obs["floor"])),
            protect=not obs["target"],
        )
        for field in ("control", "repeat", "candidate", "again"):
            if obs.get(field) is None:
                row["visible"] = False
            else:
                row[field] = float(obs[field])
        tests[label] = row
    if not drivers or len(drivers) == len(stations):
        raise ValueError("Both driven and protected regions are required")
    result = fit.surface.check_views(
        [
            dict(
                name=role,
                role=role,
                camera=captures[0]["camera"],
                captures=captures,
                tests=tests,
            )
        ]
    )[role]
    blocked = [
        k
        for k, item in result["tests"].items()
        if item["status"]
        not in (("improved",) if k in drivers else ("protected", "improved"))
    ]
    if not result["locked"]:
        blocked.append("different capture settings")
    return dict(result, blocked=blocked, visual_review=not blocked, applied=False)
