"""Separate optical motion, detector drift and perspective in paired portrait views.

All coordinates use the registered 1024 camera gate. Images remain in their native
resolution. Only small in-memory patches are sampled for the optical test.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

if __package__:
    from . import portrait_fit as fit, unreal_portrait_assembly as native
else:
    import portrait_fit as fit
    import unreal_portrait_assembly as native


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _rays(points, camera):
    p = fit._array(points)
    focal = float(camera["focal"])
    principal = fit._array(camera.get("principal", [512.0, 512.0]), (2,))
    axes = fit._axes(camera)
    _require(
        p.ndim == 2 and p.shape[1] == 2 and len(p) > 0 and 0 < focal < np.inf, "Invalid ray or focal length"
    )
    return np.column_stack(((p - principal) / focal, np.ones(len(p)))) @ axes


def transfer(points, source, destination):
    """Reframe one exposure via its rays. Changing the camera origin requires a posed surface."""
    at = fit._array(source["at"], (3,))
    _require(np.array_equal(at, fit._array(destination["at"], (3,))), "Parallax requires a surface")
    return fit.project(_rays(points, source) + at, destination)


def _hit(xyz, tri, camera, points):
    import igl

    tree = igl.AABB()
    tree.init(xyz, tri)
    rays = _rays(points, camera)
    ids, depth, w = tree.intersect_ray_first(
        xyz, tri, np.tile(fit._array(camera["at"], (3,)), (len(rays), 1)), rays
    )
    weights = np.c_[1.0 - w.sum(1), w]
    valid = (ids >= 0) & (depth > 0) & (weights.min(axis=1) >= -1.0e-6)
    return ids, weights, valid


def surface_transfer(points, source, destination, triangles, *, tolerance_mm=0.02):
    """Follow skin triangles between posed heads. Reject a nearer occluder in either view.

    The input vertices must be in centimetres and use the same vertex ordering.
    This verifies surface visibility only. Hair, lids and photographic occlusion
    still need independent masks. Never use these correspondences as image evidence.
    """
    a = np.ascontiguousarray(fit._array(source["xyz"]))
    b = np.ascontiguousarray(fit._array(destination["xyz"], a.shape))
    _require(
        a.ndim == 2 and a.shape[1] == 3 and 0 < tolerance_mm <= 0.1, "Invalid posed positions or tolerance"
    )
    tri = np.ascontiguousarray(fit._indices(triangles, len(a)), dtype=np.int64)
    _require(tri.ndim == 2 and tri.shape[1] == 3 and len(tri) > 0, "Expected matching surface triangles")
    names = list(points)
    uv = fit._array([points[n] for n in names], (len(names), 2))
    src, dst = source["camera"], destination["camera"]
    ids, w, seen = _hit(a, tri, src, uv)
    valid = np.flatnonzero(seen & (uv >= 0).all(1) & (uv < 1024).all(1))
    result = {name: dict(observed=False, reason="no source contact") for name in names}
    if not len(valid):
        return result

    def contacts(vertices):
        return np.einsum("ni,nij->nj", w[valid], vertices[tri[ids[valid]]])

    _require(np.max(abs(fit.project(contacts(a), src) - uv[valid])) <= 0.001, "Surface missed source ray")
    moved = contacts(b)
    projected = fit.project(moved, dst)
    other, weight, ok = _hit(b, tri, dst, projected)
    for j, i in enumerate(valid):
        row = result[names[i]]
        if not ok[j] or projected[j].min() < 0 or projected[j].max() >= 1024:
            row.update(reason="outside target")
            continue
        point = weight[j] @ b[tri[other[j]]]
        distance = float(np.linalg.norm(point - moved[j]) * 10.0)
        if distance > tolerance_mm:
            row.update(reason="occluded", separation_mm=distance)
            continue
        result[names[i]] = dict(
            observed=True,
            triangle=int(ids[i]),
            weights=w[i].tolist(),
            point=projected[j].tolist(),
            separation_mm=distance,
        )
    return result


def _image(frame):
    pixels = np.asarray(frame["grey"])
    _require(
        pixels.ndim == 2
        and pixels.dtype == np.uint8
        and pixels.shape[0] == pixels.shape[1]
        and pixels.shape[0] >= 256,
        "Require native undistorted square 8-bit luma",
    )
    scale = len(pixels) / 1024.0
    return gaussian_filter(pixels, 0.5 * scale), scale


def shared_gate(anchor, pair, *, radius=24, travel=16):
    """Transfer independent repeated renders into one gate and measure detector drift.

    Frames carry id, camera, grey, points (label to gate [x,y]). The caller
    verifies identity, pose, illumination and masks from the actual receipts.
    """
    frames = [anchor, *pair]
    _require(len(frames) == 3 and len({f["id"] for f in frames}) == 3, "Require two independent repeats")
    _require(8 <= radius <= 128 and 3 <= travel <= 128, "Invalid patch size")
    images = [_image(f) for f in frames]
    z = images[0][1]
    a = anchor["camera"]
    for other in pair:
        _require(set(other["points"]) == set(anchor["points"]) and anchor["points"], "Different stations")
        transfer([[512.0, 512.0]], a, other["camera"])
    r = radius + travel + 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    output = {}
    for name, value in anchor["points"].items():
        point = fit._array(value, (2,))
        p = np.c_[xx.ravel(), yy.ravel()] + np.round(point * z) / z
        samples = []
        shifts = []
        row = output[name] = dict(observed=False, reason="cropped patch")
        for n, (frame, (grey, scale)) in enumerate(zip(frames, images)):
            gate = frame["camera"]
            remote = transfer(p, a, gate) if n else p
            _require(not n or np.max(abs(transfer(remote, gate, a) - p)) < 0.005, "Camera round trip")
            if remote.min() < 0 or remote.max() * scale > len(grey) - 1:
                break
            samples.append(map_coordinates(grey, (remote * scale)[:, ::-1].T, order=1).reshape(yy.shape))
            if n:
                shifts.append(transfer([frame["points"][name]], gate, a)[0] - point)
        if len(samples) != 3:
            continue
        measure = native.patch_motion(*samples, {"site": [r, r]}, radius=radius, travel=travel)["site"]
        row.clear()
        row.update(
            observed=measure["observed"],
            motion=measure,
            landmark_delta=[v.tolist() for v in shifts],
            landmark_px=[float(np.linalg.norm(v)) for v in shifts],
        )
        if measure["observed"]:
            row["drift_px"] = [
                float(np.linalg.norm(d - [measure[t]["dx"], measure[t]["dy"]]))
                for d, t in zip(shifts, ("first", "second"))
            ]
    return dict(samples=output, units="1024-gate px", native_scale=z)


def evaluate(controls, candidates, targets, *, visible, floor=0.5):
    """Require motion toward the photo from each independent control anchor.

    Both pairs must share the same shot. Redetection is separate from movement
    of the original texture patch. Missing visibility never yields a pass.
    """
    frames = [*controls, *candidates]
    _require(
        len(controls) == len(candidates) == 2 and len({f["id"] for f in frames}) == 4 and 0 <= floor <= 1.0,
        "Provide four native frames and an uncertainty floor",
    )
    gate = frames[0]["camera"]
    _require(
        all(f["camera"] == gate and set(f["points"]) == set(targets) for f in frames)
        and set(visible) == set(targets),
        "Changed camera or station set",
    )
    patches = [shared_gate(c, candidates)["samples"] for c in controls]
    noise = shared_gate(controls[0], [controls[1], candidates[0]])["samples"]
    result = {}
    for k, target in targets.items():
        p = fit._array([f["points"][k] for f in frames], (4, 2))
        target = fit._array(target, (2,))
        dist = np.linalg.norm(p - target, axis=1)

        def score(v, limit):
            return fit.surface.measure(
                dict(
                    reference=0.0,
                    control=v[0],
                    repeat=v[1],
                    candidate=v[2],
                    again=v[3],
                    floor=limit,
                    protect=True,
                )
            )

        row = result[k] = dict(
            detector=score(dist, floor),
            residuals=(p - target).tolist(),
            visible=bool(visible[k]),
            status="unobserved",
            anchors=[],
        )
        if not visible[k] or not all(q[k]["observed"] for q in (*patches, noise)):
            continue
        limit = max(floor, noise[k]["motion"]["first"]["shift_px"])
        for i, patch in enumerate(patches):
            m = patch[k]["motion"]
            delta = np.array([[m[t]["dx"], m[t]["dy"]] for t in ("first", "second")])
            delta_control = noise[k]["motion"]["first"]
            point = p[i]
            alt = point + (1 - 2 * i) * np.array([delta_control["dx"], delta_control["dy"]])
            errors = np.linalg.norm(np.vstack([point, alt, point + delta]) - target, axis=1)
            check = score(errors, max(limit, m["noise"]["shift_px"]))
            row["anchors"].append(
                dict(
                    check,
                    delta=delta.tolist(),
                    drift_px=patch[k]["drift_px"],
                    correlation=[m[t]["correlation"] for t in ("first", "second")],
                )
            )
        statuses = {q["status"] for q in (*row["anchors"], row["detector"])}
        row["status"] = (
            "regressed"
            if "regressed" in statuses
            else "improved"
            if statuses == {"improved"}
            else "protected"
            if statuses == {"protected"}
            else "conflict"
        )
    return result
