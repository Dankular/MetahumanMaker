"""Apply verified portrait accessories to an assembled actor, one exposure at a time.

Uses the host's existing transient groom components and material instances.
No package edits. Call release before detaching the face, changing optics
or transferring the character. A different actor always needs a new binding.
"""
import hashlib
import json
import math


def _stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _near(a, b, tol):
    return len(a) == len(b) == 3 and math.dist(a, b) <= tol


def transient_registration(expected, observed):
    """Allow one fresh evaluation after a submillimetre socket lag, never its use as evidence.

    The next observation still has to match exactly. Do not retry a different
    eye shader, light setup, or pose.
    """
    if expected == observed or set(expected) != set(observed):
        return False
    if any(expected[k] != observed[k] for k in expected if k not in ('eyes','lights')):
        return False
    if set(expected['eyes']) != {'L','R'} or expected['lights'].keys() != observed['lights'].keys():
        return False
    if expected['eyes'].keys() != observed['eyes'].keys():
        return False
    shift = []
    for side, before in expected['eyes'].items():
        now = observed['eyes'][side]
        if (dict(now,translation=before['translation'],rotation=before['rotation']) != before
                or not _near(before['translation'],now['translation'],.005)
                or len(before['rotation']) != 4 or len(now['rotation']) != 4
                or not math.dist(before['rotation'],now['rotation']) <= .00001):
            return False
        shift.append([a-b for a,b in zip(now['translation'],before['translation'])])
    if not _near(*shift,.0001):
        return False
    for name,before in expected['lights'].items():
        now = observed['lights'][name]
        if (dict(now,position=before['position']) != before
                or not _near(before['position'],now['position'],.005)):
            return False
    return True


def stabilize(unreal, mount, registration, proof, spawned):
    """Match the exact camera on two checked native captures after a camera switch.

    The first socket query sometimes still contains the preceding pose. Only
    accept the measured small rigid translation. Never change focal length,
    lamp orientation or lighting ratios. Unwind on any failed readback.
    """
    role = mount["camera"]["role"]
    target = proof["views"][role]
    original = registration["views"][role]
    _check(proof["registration"] == _stamp(registration)
           and target["assembly"] == proof["assembly"] == registration["assembly"] == mount["assembly"]
           and mount["source"] == original["source"]
           and len(target["frames"]) == 2 and target["pose"] == mount["pose"]
           and target["body"] == mount["body"]
           and sorted(target["lights"]) == sorted(set(mount["relative"]) | set(mount["world"])),
           "Unrelated registered cameras")
    camera = dict(mount["camera"], at=target["at"])
    _check(_stamp(camera) == target["camera"] and _near(camera["at"], mount["camera"]["at"], .005)
           and _near(target["shift_cm"], original["shift_cm"], .005)
           and _near(target["shift_cm"], mount["shift_cm"], .005)
           and _near([x-y for x, y in zip(target["at"], original["origin"])], target["shift_cm"], .000001),
           "Camera change exceeds the checked attachment tolerance")
    if mount["camera"] == camera and mount["shift_cm"] == target["shift_cm"]:
        return mount
    actors = [a for a in spawned if a.get_actor_label() in target["lights"]]
    _check(sorted(a.get_actor_label() for a in actors) == sorted(target["lights"]),
           "Missing or duplicate temporary portrait lights")

    def position(a):
        p = a.get_actor_location()
        return [p.x, p.y, p.z]

    delta = [a-b for a,b in zip(target["shift_cm"], mount["shift_cm"])]
    old = []
    try:
        for actor in actors:
            p = position(actor)
            name = actor.get_actor_label()
            base = original["relative"].get(name, original["world"].get(name))
            _check(_near(p, [x+y for x,y in zip(base,mount["shift_cm"])], .001),
                   "Adjusted light cannot be stabilized")
            new = [x+y for x,y in zip(p, delta)]
            old.append((actor,p))
            actor.set_actor_location(unreal.Vector(*new), False, True)
            _check(_near(position(actor), new, .0001), "Portrait lamp failed to move")
    except BaseException:
        for actor, p in reversed(old):
            actor.set_actor_location(unreal.Vector(*p), False, True)
        raise
    return dict(mount, camera=camera, at=target["at"], shift_cm=target["shift_cm"])


def bind_lock(face, donor, replacement, expected, mode):
    """Only switch the removable lock. A swept-back view uses no extra strands."""
    _check(mode in ("hidden", "fitted") and donor and donor.is_visible()
           and donor.get_attach_parent() == face and donor.get_material(0),
           "Missing checked donor on the current face")
    if mode == "fitted":
        _check(replacement and replacement != donor and replacement.get_attach_parent() == face and
               replacement.get_material(0) == donor.get_material(0) and expected["curves"] > 0 and
               expected["visible"] and expected["transferred"], "Unexpected temple binding")
    try:
        donor.set_visibility(False, False)
        if replacement:
            replacement.set_visibility(mode == "fitted", False)
        _check(not donor.is_visible() and (not replacement or replacement.is_visible() == (mode == "fitted")),
               "Groom visibility mismatch")
    except BaseException:
        if replacement:
            replacement.set_visibility(False, False)
        donor.set_visibility(True, False)
        raise
    return dict(donor=donor, replacement=replacement)


def release_lock(handle):
    if handle["replacement"]:
        handle["replacement"].set_visibility(False, False)
    handle["donor"].set_visibility(True, False)
    _check(handle["donor"].is_visible() and
           (not handle["replacement"] or not handle["replacement"].is_visible()), "Lock did not release")


LIMITS = {"Iris Primary Color Value": (.25, 1.2), "Iris Global Saturation": (.5, 1.7)}


def verify_tint(record):
    _check(record["status"] == "measured_primary" and not record["applied"] and
           record["approval"] == _stamp({k:v for k,v in record.items() if k != "approval"}) and
           record["role"] == "primary" and record["coverage"]["frames"] >= 6 and
           record["coverage"]["restored"] and record["coverage"]["original_maps"]
           and set(record["checks"]) == set(record["controls"]) == {"L", "R"},
           "Incomplete per-eye colour evidence")
    for side, settings in record["controls"].items():
        _check(record["checks"][side]["eligible"] and settings and all(
            key in LIMITS and LIMITS[key][0] <= value <= LIMITS[key][1] for key, value in settings.items()),
            "Unsafe or unobserved colour on " + side)
    return record["controls"]


def apply_tint(face, record, source, refresh):
    """Apply the registered primary's controls to the same face and retain exact originals."""
    controls = verify_tint(record)
    old = []
    try:
        for side, slot in (("L", 3), ("R", 4)):
            mat = face.get_material(slot)
            _check(mat, "No native eye material")
            for key, value in source[side].items():
                _check(math.isclose(mat.get_scalar_parameter_value(key), value, abs_tol=.000001),
                       "Unrelated starting eye material")
            for key, value in controls[side].items():
                old.append((mat, key, source[side][key]))
                mat.set_scalar_parameter_value(key, value)
        _check(refresh(), "Face proxy refresh failed")
        result = tint_state(face, controls, source)
        return dict(original=old, proof=dict(approval=record["approval"], controls=controls,
                                             original=source, values=result))
    except BaseException:
        release_tint(dict(original=old), refresh)
        raise


def tint_state(face, controls, source):
    result = {}
    for side, slot in (("L", 3), ("R", 4)):
        material = face.get_material(slot)
        desired = dict(source[side], **controls[side])
        values = {k:material.get_scalar_parameter_value(k) for k in desired}
        _check(all(math.isclose(values[k],v,abs_tol=.000001) for k,v in desired.items()),
               "Unverified or changed eye material")
        result[side] = values
    return result


def release_tint(handle, refresh):
    for mat, key, original in reversed(handle["original"]):
        mat.set_scalar_parameter_value(key, original)
    if handle["original"]:
        _check(refresh(), "Original proxy refresh failed")
        _check(all(mat.get_scalar_parameter_value(k) == v for mat,k,v in handle["original"]),
               "Colour release mismatch")


def tail_binding(expected, actual):
    """Ignore transient collection serials. Require the exact material name and verified archive."""
    def normalized(row):
        return dict(row, material=row["material"].rsplit(".",1)[-1])
    _check(expected["visible"] and expected["transferred"] and expected["curves"] > 0
           and normalized(expected) == normalized(actual), "Different eyebrow attachment")
    return dict(curves=actual["curves"], label=actual["label"], token=actual["token"],
                archive=actual["archive"], material=normalized(actual)["material"])
