"""An isolated profile surface experiment on an existing bound DNA.

One scalar per free vertex moves it along its primary camera ray in the
registered pose. The ray is pulled back through each skin matrix into bind
space. Other views constrain their original contours and projected windings.
A candidate is never a new identity selection.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, eye, hstack, vstack

if __package__:
    from . import portrait_dna as dna, portrait_dna_writer as writer, portrait_fit as fit
else:
    import portrait_dna as dna
    import portrait_dna_writer as writer
    import portrait_fit as fit


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _effect(view, vector):
    return np.einsum("ijk,ik->ij", view["linear"], vector)


def _windings(tri, view, step=None):
    points = view["xyz"] if step is None else view["xyz"] + _effect(view, step)
    xyz = (points - view["camera"]["at"])[tri]
    normal = np.cross(xyz[:, [1, 2, 0]], xyz[:, [2, 0, 1]])
    return (xyz[:, 0] * normal[:, 0]).sum(1), normal


def contour(tri, view):
    """Lock endpoints of every original silhouette including internal occlusions."""
    sign, _ = _windings(tri, view)
    pos = np.zeros(len(view["xyz"]), bool)
    neg = pos.copy()
    pos[tri[sign >= 0]] = True
    neg[tri[sign <= 0]] = True
    a, b, count = np.unique(
        np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
        axis=0,
        return_index=True,
        return_counts=True,
    )
    mask = pos & neg
    mask[a[count != 2]] = True
    return mask


def _rays(view, free):
    xyz = view["xyz"][free]
    rays = view["camera"]["at"] - xyz
    vector = np.linalg.solve(view["linear"][free], rays[:, :, None])[:, :, 0]
    vector /= np.linalg.norm(vector, axis=1)[:, None]
    result = np.zeros_like(view["xyz"], dtype=float)
    result[free] = vector
    return result


def _derivatives(view, stations, vector, free, width):
    camera = view["camera"]
    axes = fit._axes(camera)
    xyz = view["xyz"]
    uv = fit.project(xyz, camera) * width / 1024.0
    effect = _effect(view, vector)
    rows = []
    for sample in stations:
        i, j = fit._indices(sample["edge"], len(xyz))
        t = float(sample["material_fraction"])
        normal = fit._array(sample["ray"], (2,))
        err = float(sample["error_px"])
        _check(
            np.isfinite(err)
            and abs(err) > 0.25
            and 0 <= t <= 1
            and np.isclose(np.linalg.norm(normal), 1.0),
            "Unresolved profile station",
        )
        tangent = uv[j] - uv[i]
        perp = tangent[::-1] * [1, -1]
        _check(abs(perp @ normal) > 0.1 * np.linalg.norm(perp), "Grazing profile scan")
        x, y, z = axes @ ((1 - t) * xyz[i] + t * xyz[j] - camera["at"])
        jac = np.array([[1.0, 0.0, -x / z], [0.0, 1.0, -y / z]]) @ axes
        direction = -np.sign(err) * perp @ jac * (camera["focal"] * width / (1024.0 * z * (perp @ normal)))
        row = np.zeros(len(xyz))
        row[[i, j]] = (effect[[i, j]] @ direction) * [1 - t, t]
        rows.append(row[free])
    return np.array(rows)


def _difference(a, b, wa, wb, size, free):
    cols = np.column_stack([a, b]).ravel()
    values = np.column_stack([wa, wb]).ravel()
    return csr_matrix((values, (np.arange(len(a)).repeat(2), cols)), shape=(len(a), size))[:, free]


def solve(
    vertices, triangles, fixed, views, stations, *, width, maximum_cm=0.31, support_px=5.0, releases=()
):
    """Return a local rest-space displacement in cm. Retrace exact silhouettes after solving.

    Views contain a perspective camera, posed xyz and skin matrix per rest vertex.
    Profile offset_cm holds the previously verified pose correction. Other views
    constrain shape independently. Width and error_px refer to the profile gate.
    """
    base = fit._array(vertices)
    m = len(base)
    tri = fit._indices(triangles, m)
    _check(
        base.shape == (m, 3)
        and tri.shape == (len(tri), 3)
        and len(tri)
        and len(fixed)
        and 0 < maximum_cm <= 0.45
        and 0 < support_px <= 6.0
        and len(stations) >= 3
        and np.isfinite(width)
        and width > 0,
        "Invalid profile surface",
    )
    _check({"primary", "support", "profile", "oblique"} <= set(views), "Missing registered view")
    locked = np.zeros(m, bool)
    locked[fit._indices(fixed, m)] = True
    for name, view in views.items():
        fit._array(view["xyz"], base.shape)
        fit._array(view["linear"], (m, 3, 3))
        _check(view["camera"]["role"] == name, "Camera mismatch")
        if name != "profile":
            locked |= contour(tri, view)
    free = np.flatnonzero(~locked)
    n = len(free)
    _check(0 < n <= min(m, 4096), "Unbounded or fully protected region")
    vector = _rays(views["primary"], free)
    camera = views["profile"]
    gains = _derivatives(camera, stations, vector, free, width)
    targets = np.abs([s["error_px"] for s in stations])
    if not np.any(gains > 1e-8):
        vector *= -1.0
        gains *= -1.0
    _check(np.any(gains > 1e-8), "No supported depth response")
    changed = tri[~locked[tri].all(1)]
    pairs = changed[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    a, b = np.unique(np.sort(pairs, axis=1), axis=0).T
    lengths = np.linalg.norm(base[b] - base[a], axis=1)
    _check(lengths.min() > 1e-8, "Degenerate jaw edge")
    # Preserve projected winding in each protected view, including triangles
    # immediately behind the visible edge. Check exact signs again afterward.
    tables = [csr_matrix(gains), csr_matrix(-gains)]
    rhs = [targets, np.zeros(len(targets))]
    max_step = np.full(n, maximum_cm)
    checks = [(base, np.zeros_like(base), vector)]
    for name, view in list(views.items()) + [("profile", item) for item in releases]:
        effect = _effect(view, vector)
        if name != "profile":
            determinant, normal = _windings(changed, view)
            coefficients = -np.sign(determinant)[:, None] * (normal * effect[changed]).sum(2)
            matrix = csr_matrix(
                (coefficients.ravel(), (np.arange(len(changed)).repeat(3), changed.ravel())),
                shape=(len(changed), m),
            )
            tables.append(matrix[:, free])
            rhs.append(0.70 * abs(determinant))
            # The exact perspective shift is monotonic on a single ray.
            uv = fit.project(view["xyz"][free], view["camera"])
            projected = fit.project(view["xyz"][free] + maximum_cm * effect[free], view["camera"])
            shift = np.linalg.norm(projected - uv, axis=1)
            max_step = np.minimum(max_step, 0.98 * maximum_cm * support_px / np.maximum(shift, 1e-8))
        previous = fit._array(view.get("offset_cm", np.zeros_like(base)), base.shape)
        checks.append((view["xyz"], np.zeros_like(base), effect))
        if np.any(previous):
            checks.append((view["xyz"] - previous, previous, effect))
    # Smooth the scalar field without smoothing the mesh or landmark coordinates.
    adj = csr_matrix((1 / np.tile(lengths, 2), (np.r_[a, b], np.r_[b, a])), shape=(m, m))[free, :]
    lap = eye(n) - diags(1 / np.maximum(1e-10, adj.sum(1).A.ravel())) @ adj[:, free]
    energy = np.r_[0.004 - gains.sum(0), np.full(n, 1.25)]
    constraints = [vstack([hstack([lap, -eye(n)]), hstack([-lap, -eye(n)])])]
    limits = [np.zeros(2 * n)]
    # Initial bound on neighboring depth increments. Add sparse supporting
    # planes on violated Euclidean edge-gradient balls, including the prior
    # jaw pose. One-sided bounds alone are insufficient at a rotated joint.
    gradient = _difference(a, b, -np.ones(len(a)), np.ones(len(a)), m, free)
    tables.extend([gradient, -gradient])
    rhs.extend([0.216 * lengths, 0.216 * lengths])
    for _ in range(18):
        matrix = vstack(tables)
        constraints.append(hstack([matrix, csr_matrix((matrix.shape[0], n))]))
        limits.append(np.concatenate(rhs))
        solved = linprog(
            energy,
            A_ub=vstack(constraints),
            b_ub=np.concatenate(limits),
            bounds=[(0.0, v) for v in max_step] + [(0.0, None)] * n,
        )
        _check(solved.success, "Could not retain all edge guards")
        factors = np.zeros(m)
        factors[free] = solved.x[:n]
        tables, rhs = [], []
        for xyz, prior, effect in checks:
            old = prior[b] - prior[a]
            bound = 0.218 * np.linalg.norm(xyz[b] - xyz[a], axis=1)
            bound = np.maximum(bound, np.linalg.norm(old, axis=1))
            delta = effect * factors[:, None]
            diff = old + delta[b] - delta[a]
            norm = np.linalg.norm(diff, axis=1)
            bad = norm > bound + 2e-6
            if bad.any():
                axis = diff[bad] / norm[bad, None]
                i, j = a[bad], b[bad]
                tables.append(
                    _difference(i, j, -(effect[i] * axis).sum(1), (effect[j] * axis).sum(1), m, free)
                )
                rhs.append(bound[bad] - (old[bad] * axis).sum(1))
        if not tables:
            break
    else:
        raise ValueError("Surface pressure did not converge")
    result = vector * factors[:, None]
    _check(np.max(gains @ factors[free]) > 0.25, "No resolvable movement")
    return result


def verify(vertices, triangles, delta, fixed, views):
    """Recheck the float32 readback, including every projected silhouette."""
    base = fit._array(vertices)
    step = fit._array(delta, base.shape)
    tri = fit._indices(triangles, len(base))
    _check(not np.any(step[fit._indices(fixed, len(base))]), "Changed protected vertices")
    result = {}
    for name, view in views.items():
        effect = _effect(view, step)
        xyz = view["xyz"]
        uv = fit.project(xyz, view["camera"])
        motion = fit.project(xyz + effect, view["camera"]) - uv
        before, _ = _windings(tri, view)
        after, _ = _windings(tri, view, step)
        changed = int((np.sign(before) != np.sign(after)).sum())
        mask = contour(tri, view)
        outline = float(np.linalg.norm(motion[mask], axis=1).max(initial=0.0))
        maximum = float(np.linalg.norm(motion, axis=1).max())
        guard = fit._mesh_guard(xyz, effect, tri)
        _check(guard["tested"] and not guard.get("blocked"), "Strained jaw in " + name)
        if name != "profile":
            _check(not changed and outline < 1e-6, "Changed silhouette " + name)
            _check(maximum <= (0.001 if name == "primary" else 6.0), "Excess transfer " + name)
        result[name] = dict(winding_changes=changed, contour_px=outline, surface_px=maximum, mesh=guard)
    return result


def encode_lod0(reader, data, displacement):
    """Patch the existing head LOD0 only. Other LODs must remain disabled in a trial."""
    out = bytearray(data)
    cursor = reader["layers"](out)["geom"]
    _check(cursor.number() == 50, "Unknown DNA layout")
    end = cursor.number() + cursor.at
    pos = cursor.at
    src = cursor.columns()
    _check(len(src) == 24049, "Not a native LOD0 head")
    step = fit._array(displacement, src.shape)
    _check(0 < np.linalg.norm(step, axis=1).max() < 0.451, "Unsafe surface displacement")
    cursor.columns(2)
    normal_pos = cursor.at
    original = cursor.columns()
    ids = cursor.vector("u4")
    cursor.vector("u4")
    _check(np.array_equal(ids, cursor.vector("u4")), "Unexpected split normals")
    faces = [cursor.vector("u4") for _ in range(cursor.number())]
    tri = ids[np.array([(f[0], f[i - 1], f[i]) for f in faces for i in range(2, len(f))])]
    updated = (src + step).astype(np.float32)
    _check(writer.safe(src, tri, updated), "Unsafe native mesh")
    changed = np.any(updated != src, axis=1)
    normal_changed = np.flatnonzero(changed)
    normal = original.copy()
    normal[normal_changed] = writer.normals(updated, tri, original)[normal_changed]
    writer.put_columns(cursor, pos, updated)
    writer.put_columns(cursor, normal_pos, normal)
    result = bytes(out)
    before = reader["layers"](data)
    after = reader["layers"](result)
    _check(
        all(before[k].data == after[k].data for k in before if k != "geom")
        and after["geom"].data[end:] == before["geom"].data[end:]
        and after["geom"].data[:pos] == before["geom"].data[:pos]
        and dna.layout_digest(reader, data) == dna.layout_digest(reader, result),
        "Altered bind data",
    )
    first = dna.parts_from(reader, result)[0]["head"]
    _check(np.array_equal(first, updated), "Head readback mismatch")
    return result, first.astype(float) - src, normal_changed
