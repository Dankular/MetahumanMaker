"""Reversible per-view changes inferred from repeated measurements on a fitted actor.

Input positions and control displacement fields are in world cm. Registration
and brow height use the same camera gate in both frames. A proposal only
reverts existing pose contributions. It never writes shared shape or assets.
"""
from itertools import combinations
import re

import numpy as np

if __package__:
    from .portrait_fit import project
else:
    from portrait_fit import project


def _finite(value, shape):
    a = np.asarray(value, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Invalid measured field")
    return a


def release_brow(*, side, camera, reference, frames, vertices, layer, original,
                 current, response, protect, allowed):
    """Undo an overcorrection only if every observed tail ray benefits.

    Each frame supplies measured heights for outer, crest and inner plus
    their ray intersections (17 triangles and barycentric weights each).
    The vertical axis is the second column of the inverse eye-span
    coordinate transform from the camera gate to 370-unit chords. Positive
    heights run upwards. Protect every native lid and inner-brow vertex.
    """
    if side not in ("L", "R") or layer["tag"] != "brow."+side:
        raise ValueError("Wrong brow side")
    if len(frames) != 2 or not all(q.get("id") for q in frames) or frames[0]["id"] == frames[1]["id"]:
        raise ValueError("Two independent exposures required")
    if not .6 <= float(camera.get("trust", 0.)) <= 1.:
        return dict(status="held", reason="uncertain camera")
    sections = ("outer", "crest", "inner")
    if any(k not in reference for k in sections[:2]) or any(
            k not in f["heights"] or k not in f["hits"] for f in frames for k in sections):
        return dict(status="held", reason="unobserved station")
    target = _finite([reference[k] for k in sections[:2]], (2,))
    measured = _finite([[f["heights"][k] for k in sections] for f in frames], (2, 3))
    residual = measured[:, :2]-target
    noise = np.abs(measured[1, :2]-measured[0, :2])
    if (residual[0, 0]*residual[1, 0] <= 0 or np.min(np.abs(residual[:, 0])) <= noise[0]):
        return dict(status="held", reason="tail inside repeat range")
    xyz = np.asarray(vertices, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected world vertices")
    ids = np.asarray(protect)
    if ids.dtype.kind not in "iu" or ids.ndim != 1 or not ids.size or ids.min() < 0 or ids.max() >= len(xyz):
        raise ValueError("Invalid protected geometry")
    valid, excluded = {}, {}
    samples = []
    for frame in frames:
        axis = _finite(frame["axis"], (2,))
        if np.linalg.norm(axis) <= 0:
            raise ValueError("Missing height scale")
        for k in sections:
            hit = frame["hits"][k]
            t = np.asarray(hit["indices"])
            w = _finite(hit["weights"], (17, 3))
            if (t.shape != w.shape or t.dtype.kind not in "iu" or t.min() < 0 or t.max() >= len(xyz)
                    or w.min() < -1e-7 or np.max(np.abs(w.sum(1)-1.)) > 1e-7):
                raise ValueError("Invalid ray contact")
            base = np.einsum("ij,ijk->ik", w, xyz[t])
            samples.append((t, w, base, project(base, camera), axis))
    for joint, offset in layer["joint_offsets"].items():
        if not re.fullmatch("FACIAL_"+side+r"_12IPV_Forehead(?:In|Mid|Out)\d{1,2}", joint):
            raise ValueError("Unrelated brow control")
        old = _finite(original.get(joint, [0.]*3), (3,))
        now = _finite(current[joint], (3,))
        step = _finite(offset, (3,))
        if (np.max(np.abs(now-old-step)) > 1e-6 or np.linalg.norm(step) > .201
                or np.linalg.norm(old) > .55 or np.linalg.norm(now) > .55):
            raise ValueError("Changed or out-of-range brow contribution")
        if joint not in allowed:
            excluded[joint] = "shared eye support"
            continue
        motion = _finite(response[joint], xyz.shape)
        if np.max(np.abs(motion[ids])) > 1e-8:
            excluded[joint] = "protected native curve"
            continue
        rays = np.array([np.einsum("ij,ijk->ik", w, motion[t]) for t, w, *_ in samples])
        if np.max(np.abs(rays[[2, 5]])) > 1e-8:
            excluded[joint] = "inner brow"
            continue
        if not np.any(rays):
            excluded[joint] = "no observed response"
            continue
        valid[joint] = rays
    if len(valid) > 10:
        raise ValueError("Split large layers into individual brow tails")
    best = None
    for count in range(1, len(valid)+1):
        for names in combinations(sorted(valid), count):
            motion = sum(valid[name] for name in names)
            shifts = np.array([-(project(base+delta, camera)-uv)@axis
                               for (_, _, base, uv, axis), delta in zip(samples, motion)])
            shifts = shifts.reshape(2, 3, 17)
            after = residual[:, :, None] + shifts[:, :2]
            gain = np.abs(residual[:, :, None])-np.abs(after)
            if (np.min(gain[:, 0]) <= noise[0] or np.min(gain[:, 1]) < -1e-6
                    or np.max(np.abs(shifts[:, 2])) > 1e-6 or np.any(after*residual[:, :, None] < 0.)):
                continue
            score = (float(np.min(gain[:, 0])), -count)
            if best is not None and best[0] >= score:
                continue
            best = (score, names, shifts, gain)
    if best is None:
        return dict(status="held", excluded=excluded, reason="no protected rollback")
    _, names, shifts, gain = best
    trial = dict(current)
    for k in names:
        if k in original:
            trial[k] = list(original[k])
        else:
            del trial[k]
    return dict(status="trial_only", side=side, undo=list(names), joint_offsets=trial,
                excluded=excluded, protected_vertices=len(np.unique(ids)),
                target=target.tolist(), measured=measured.tolist(),
                repeat_noise=noise.tolist(), height_change=shifts.tolist(), gain=gain.tolist(),
                units="370-unit canthal chord", dna_change=False, native_verified=False)
