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


def brow_infill(*, side, sides, roots_cm, traces, target, measured, blocked, active=False):
    """Select existing, surface-tested fibres above an independently visible low ridge.

    traces[exposure, strand, knot] is (outer-to-inner fraction, upward
    optical height). Reserve the inner third and exclude already active
    hair. Keep disjoint roots and the donor's actual arc, width and taper.
    This is a local pose accessory and must not replace a shared groom.
    """
    sides = np.asarray(sides)
    n = len(sides)
    if side not in ("L", "R") or sides.shape != (n,) or not np.isin(sides, ["L", "R"]).all():
        raise ValueError("Invalid anatomical sides")
    if active:
        return dict(status="held", reason="donor already active")
    roots = _finite(roots_cm, (n, 3))
    tests = np.asarray(blocked)
    w = np.asarray(traces)
    if (w.ndim != 4 or w.shape[2] < 2 or tests.shape != (n,) or tests.dtype.kind != "b"):
        raise ValueError("Missing clearance tests or projected curves")
    w = _finite(w, (2, n, w.shape[2], 2))
    t, y = w[..., 0], w[..., 1]
    ref = _finite(target, (2,))
    before = _finite(measured, (2, 2))
    noise = abs(before[1]-before[0])
    if np.any(ref-before <= np.maximum(.5, 2.*noise)):
        return dict(status="held", reason="no persistent low ridge on both stations")
    # Reject any curve whose tip or root reaches the inner station or
    # crosses below the observed ridge. Check each observation separately.
    ok = (sides == side) & ~tests
    for j in (0, 1):
        lo = np.interp(t[j], [.11, .38], before[j])
        hi = np.interp(t[j], [.11, .38], ref)
        ok &= np.all((t[j] >= -.08) & (t[j] <= .58) &
                     (y[j] > lo) & (y[j] < hi+10.), axis=1)
    pick = []
    coverage = np.zeros((2, 2, 17), int)
    if ok.any():
        kept = np.flatnonzero(ok)
        # Work outwards in native donor order. Thin by root distance
        # rather than changing the radii of the remaining fibres.
        for i in kept:
            if pick and np.min(np.linalg.norm(roots[pick]-roots[i], axis=1)) < .013:
                continue
            pick.append(int(i))
            for j, centre in enumerate((.11, .38)):
                taps = np.linspace(centre-.09, centre+.09, 17)[None, :]
                curve = t[:, i]
                coverage[:, j] += (taps >= curve.min(1)[:, None]) & (taps <= curve.max(1)[:, None])
    if np.min(coverage) < 1:
        return dict(status="held", reason="uncovered optical ray", coverage=coverage.tolist())
    return dict(status="trial_only", side=side, indices=pick, coverage=coverage.tolist(),
                target=ref.tolist(), measured=before.tolist(), noise=noise.tolist(),
                shared=False, dna_change=False, native_verified=False)


def support_lips(fit, row, index, report):
    """Select one bounded cosmetic change on the exact tested support pose.

    Each registration carries RGB values in control, repeat, candidate,
    again, restored order. Both lips must get closer on every channel.
    A target crossing is returned explicitly for visual review. It can
    never compensate for a regression on another channel or station.
    """
    import hashlib
    import json

    def stamp(item):
        return hashlib.sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()

    if type(index) is not int or index < 1 or row["view"]["role"] != "support":
        return None
    b = report["trial"]["binding"]
    if (b["index"] != index or b["row"] != stamp(row) or b["camera"] != stamp(row["view"])
            or not report["dna"] == b["dna"] == fit["dna"] == row["dna"]
            or not report["version"] == b["fields"] == fit["materials"]["version"]
            or b["parent"] != fit["parent"] or stamp(b) != report["trial"]["token"]):
        raise ValueError("Different staged support pose or material")
    paired = fit["correctives"]["registered"]["support_"+str(index)]
    # This test compares the colour of the observed lip patch in place.
    # A matched mouth does not certify geometric registration of the head.
    camera = paired["optical"]["camera"]
    if (not camera["matched"] or not camera["stable"]["mouth"]
            or paired["reference"] != b["source"] or paired["camera"] != b["camera"]
            or report["trial"]["status"] != "trial_only" or report["trial"]["geometry_change"]
            or not report["restored"] or not report["locked"] or report["applied"]):
        return None
    observations = report["trial"]["observations"]
    if len(observations) != 2:
        return None
    for frame in observations.values():
        for region in ("upperLip", "lowerLip"):
            part = frame[region]
            if not part["pixels"] == part["hits"] == part["affected"] > 0:
                return None
        if any(part["affected"] for name, part in frame.items() if name not in ("upperLip", "lowerLip")):
            return None
    frames = ("control", "repeat", "candidate", "again", "restore")
    if (set(report["frames"]) != {"lip_"+k for k in frames}
            or not all(re.fullmatch("[a-f0-9]{64}", s) for s in report["frames"].values())
            or len(set(report["captures"])) != 5 or len(report["captures"]) != 5):
        raise ValueError("Require five separate exposures")
    gain = b["scale"]
    if type(gain) not in (int, float) or not .85 <= gain < 1.:
        return None
    original = b["original"]
    after = dict(original)
    for k in ("lipUpper", "lipLower"):
        if not 0. < original[k] <= 1. or original[k] != row["makeup"]["zones"][k]:
            raise ValueError("Unmatched lip pigment")
        after[k] = round(gain*original[k], 4)
    if (after != b["candidate"] or any(report["layers"][k] !=
            (after if k in ("candidate", "again") else original) for k in frames)):
        raise ValueError("The live makeup stack changed outside the test")
    targets = paired["optical"]["measured"]["display_rgb"]
    changes = []
    for anchor in frames[:2]:
        seen = report["stations"][anchor]
        for name in ("upperLip", "lowerLip", "nose", "underEyeL", "underEyeR", "cheekL", "cheekR"):
            rgb = _finite(seen[name]["rgb"], (5, 3))
            if np.min(rgb) < 0. or np.max(rgb) > 255.:
                raise ValueError("Expected display RGB")
            prior, changed = rgb[[0, 1, 4]], rgb[2:4]
            spread = np.ptp(prior, axis=0)
            if np.any(abs(rgb[4]-rgb[0]) > np.maximum(1., abs(rgb[1]-rgb[0]))):
                return None
            if name not in ("upperLip", "lowerLip"):
                if np.any(np.ptp(rgb, axis=0) > np.maximum(1., spread)):
                    return None
                continue
            if not targets[name]["observed"]:
                return None
            target = _finite(targets[name]["reference"], (3,))
            noise = np.maximum(spread, np.ptp(changed, axis=0))
            improvement = np.min(abs(prior-target), axis=0)-np.max(abs(changed-target), axis=0)
            if np.any(improvement <= np.maximum(1., 2.*noise)):
                return None
            for i, code in enumerate("RGB"):
                if np.any((prior[:, i, None]-target[i])*(changed[None, :, i]-target[i]) < 0.):
                    changes.append(anchor+"/"+name+"/"+code)
    return dict(controls={"lips": gain}, original=b["row"], dna=b["dna"], version=b["fields"],
                gain=gain, index=index, proof=stamp(report), crossed=changes)
