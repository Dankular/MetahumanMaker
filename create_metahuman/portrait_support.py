"""Independent support-view lighting tests and reversible preview.

The host binds a single camera and child, supplies matched captures and
segmentation, and checks file hashes before using this module. The portable
worker evaluates each fixed patch separately. A verified review can retain
one display-code boundary while leaving the strict numeric veto on record.
No assets are saved or changed by this module.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field as state_field


def stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass
class Session:
    """One inspected support view and its temporary actors. Keep lease until restore."""

    row: dict
    stage: str
    dna: str
    version: str
    body_pose: object
    lamps: list
    iris: dict | None = None
    lease: dict = state_field(default_factory=dict)
    mount: dict | None = None


def verified_row(session, b):
    """Allow only an exact row or its sole approved iris saturation change.

    A live float32 receipt can differ from the authored scalar by a few
    decimals. A candidate scalar counts only if it recovers the *exact*
    original digest. Never rewrite the live eye material.
    """
    row = session.row
    if row["view"]["role"] != "support" or stamp(row["view"]) != b["camera"]:
        return False
    if stamp(row) == b["row"]:
        return True
    iris = session.iris
    key = "Iris Global Saturation"
    params = row["trial"].get("eye_optics", {})
    if (
        not iris
        or iris.get("variable") != key
        or not iris.get("proof")
        or iris.get("dna") != b["dna"]
        or iris.get("version") != b["fields"]
        or params.get(key) != iris["value"]
        or not 0.45 <= iris["value"] <= 1.85
    ):
        return False
    old = iris["original"]
    for value in [old] + [round(old, i) for i in range(1, 9)]:
        if not math.isclose(value, old, abs_tol=0.00001):
            continue
        back = dict(row, trial=dict(row["trial"], eye_optics={**params, key: value}))
        if stamp(back) == b["row"]:
            return True
    return False


def compare_codes(d):
    """Report worst endpoints across each pair. A close overlap never counts as a win."""
    if any(v is None or not math.isfinite(v) for v in d):
        return dict(status="unobserved")
    a, b = [abs(float(v)) for v in d[:2]], [abs(float(v)) for v in d[2:]]
    noise = max(0.5, max(a) - min(a), max(b) - min(b))
    worst, best = min(a) - max(b), max(a) - min(b)
    return dict(
        status="improved" if worst > noise else "regressed" if best < -noise else "within_repeat",
        before=a,
        after=b,
        noise=noise,
        worst_gain=worst,
        best_gain=best,
    )


_BOUNCE = "Portrait diffuse bounce"
_KEY = "Portrait soft key"


def bounce_gains(display):
    """Use only the smallest persistent shadow-side correction shared by both regions."""

    def linear(x):
        x = float(x) / 255.0
        if not 0 < x < 1:
            raise ValueError("Clipped or missing display sample")
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    supports = []
    for side in "LR":
        cheek, eye = (display[part + side] for part in ("cheek", "underEye"))
        if all(r.get("observed") and all(r["persistent"]) for r in (cheek, eye)) and all(
            r["reference"][1] < display[part + ("R" if side == "L" else "L")]["reference"][1]
            for part, r in [("cheek", cheek), ("underEye", eye)]
        ):
            supports.append(side)
    if len(supports) != 1:
        raise ValueError("Missing bilateral evidence for a shadow-side bounce")
    (side,) = supports
    gains = []
    for i in range(3):
        ratios = [
            linear(v["reference"][i]) / linear(v[key][i])
            for v in (display["cheek" + side], display["underEye" + side])
            for key in ("control", "repeat")
        ]
        if min(ratios) <= 1 <= max(ratios):
            raise ValueError("Shadow-side observations disagree")
        # The return contributes only part of the incident radiance. Probe
        # a bounded response at half contribution before any adoption.
        gain = 1.0 + 2.0 * (min(ratios, key=lambda q: abs(q - 1.0)) - 1.0)
        gains.append(round(max(0.5, min(1.8, gain)), 6))
    if not min(gains) < 1 < max(gains):
        raise ValueError("This is a brightness discrepancy, not a local cast")
    return side, gains


def key_probe(row, key, side, patches, contact, blocked, *, balanced=False):
    """Approximate direct panel irradiance on the posed skin, including geometric self-shadow.

    This is only a safety check for a native trial. It excludes SSS, BRDF,
    post-processing, hair and indirect illumination.
    """
    import numpy as np

    size = row["trial"]["key"]["size"]
    shift = np.array(row["trial"]["key"]["pos"])
    centre = np.asarray(key["position"]) - shift
    sign = 1 if side == "L" else -1
    fraction = 0.46 if balanced else 1.0
    az = math.atan2(shift[1], shift[0]) + math.radians(2.5 * fraction * sign)
    el = math.asin(shift[2] / np.linalg.norm(shift)) - math.radians(0.5 if balanced else 1.0)
    candidate = np.linalg.norm(shift) * np.array(
        [math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]
    )

    def norm(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    other = "R" if side == "L" else "L"
    names = (
        "nose",
        "cheek" + other,
        "underEye" + other,
        "upperLip",
        "lowerLip",
        "cheek" + side,
        "underEye" + side,
    )
    cells = (np.arange(8) + 0.5) / 8 - 0.5

    def flux(p, skin, normals):
        f = norm(p)
        right = norm(np.cross(f, [0.0, 0.0, 1.0]))
        up = norm(np.cross(f, right))
        panel = (
            centre
            + p
            + size * (np.outer(np.tile(cells, 8), right) + np.outer(np.repeat(cells, 8) * 0.86, up))
        )
        origin = skin + 0.001 * normals
        rays = panel[None] - origin[:, None]
        lengths = np.linalg.norm(rays, axis=-1)
        dirs = rays / lengths[:, :, None]
        irradiance = (
            np.maximum(np.einsum("ijk,ik->ij", dirs, normals), 0.0)
            * (dirs @ f)
            * (1.0 - (lengths / 240.0) ** 4) ** 2
            / lengths**2
        )
        hits = blocked(np.repeat(origin, len(panel), 0), dirs.reshape(-1, 3))
        return (irradiance * (~np.asarray(hits, dtype=bool).reshape(lengths.shape))).sum()

    observed = {}
    if len(patches) != 2:
        raise ValueError("Two independent registrations required")
    for label, boxes in patches.items():
        tests = observed[label] = {}
        for name in names:
            x, y, X, Y = boxes[name]
            uv = np.stack(np.meshgrid(np.linspace(x, X, 6), np.linspace(y, Y, 6)), -1).reshape(-1, 2) / 2.0
            skin = contact(uv)
            du, dv = (contact(uv + h) - contact(uv - h) for h in ([1.0, 0.0], [0.0, 1.0]))
            valid = np.isfinite(skin + du + dv).all(1) & (np.linalg.norm(np.cross(du, dv), axis=1) > 1.0e-8)
            if valid.sum() < (30 if name in names[-2:] else 36):
                raise ValueError("Insufficient independent panel contacts for " + name)
            skin = skin[valid]
            normals = norm(np.cross(du[valid], dv[valid]))
            normals[(normals * (skin - row["view"]["at"])).sum(-1) > 0.0] *= -1.0
            before, after = (float(flux(p, skin, normals)) for p in (shift, candidate))
            if not before > 0 or not after > 0:
                raise ValueError("Unlit panel station")
            tests[name] = dict(contacts=int(valid.sum()), ratio=after / before)
    # Intersect every separate non-regression interval. Never use a
    # bilateral compromise that lets one bright-side patch get worse.
    protected = [v[k]["ratio"] for v in observed.values() for k in names[1:3]]
    lo, hi = max(0.999 / x for x in protected), min(1.001 / x for x in protected)
    if not 0.98 < lo <= hi < 1.03:
        raise ValueError("No common safe key power")
    gain = (lo + hi) / 2.0
    for tests in observed.values():
        for name, q in tests.items():
            q["estimated_change"] = gain * q["ratio"] - 1.0
            if (
                name == "nose"
                and not -0.07 * fraction < q["estimated_change"] < -0.03 * fraction
                or name in names[3:5]
                and abs(q["estimated_change"]) > 0.06
                or name in names[-2:]
                and abs(q["estimated_change"]) > 0.16
            ):
                raise ValueError("Key movement risks " + name)
    return dict(
        centre=centre.tolist(),
        original=key,
        candidate=dict(key, position=(centre + candidate).tolist(), intensity=gain * key["intensity"]),
        forecast=observed,
    )


def _bounce_read(u, c):
    color = c.get_light_color()
    return dict(
        rgb=[color.r, color.g, color.b],
        intensity=c.intensity,
        specular=c.get_editor_property("specular_scale"),
    )


def key_match(actual, expected):
    return (
        math.dist(actual["position"], expected["position"]) < 0.0001
        and abs(actual["intensity"] - expected["intensity"]) < 0.00001
        and actual["specular"] == expected["specular"]
    )


def mounted_panel(b, position, *, mount=None):
    """Rebase on the live nose mount, keeping both calibrated vectors fixed.

    Both transient rectangles attach to the same nose-tip frame. The native
    pose tolerance is 0.01 mm, or 0.001 cm in Unreal. Lamp drift inside a
    single matched series remains forbidden.
    """
    offset = [v - w for v, w in zip(position, b["light"]["position"])]
    nominal = [0.0, 0.0, 0.0]
    if mount is not None:
        if (mount['source'] != b['camera'] or mount['body'] != b['pose']
                or mount['relative'].get(_BOUNCE) != b['light']['position']
                or mount['relative'].get(_KEY) != b['panel']['original']['position']):
            raise ValueError('Unregistered support panel')
        nominal = mount['shift_cm']
    if len(offset) != 3 or not math.dist(offset, nominal) <= 0.001:
        raise ValueError("Different native nose mount")

    def shift(x):
        return [p + d for p, d in zip(x, offset)]

    src = b["panel"]
    return dict(
        centre=shift(src["centre"]),
        **{k: dict(src[k], position=shift(src[k]["position"])) for k in ("original", "candidate")},
    )


def _trim_panel(u, s, trial, restore=False):
    slot = "_support_panel_guard"
    saved = s.lease.get(slot)
    if restore:
        if saved:
            token, obj, c, pos, turn, intensity = saved
            if token != trial["token"]:
                raise ValueError("Different key trial")
            obj.set_actor_location_and_rotation(pos, turn, False, True)
            c.set_intensity(intensity)
            if (obj.get_actor_location() - pos).length() > 0.0001 or c.intensity != intensity:
                raise RuntimeError("Support key did not reset")
            s.lease.pop(slot, None)
        return
    (bounce,) = [a for a in s.lamps if a.get_actor_label() == _BOUNCE]
    at = bounce.get_actor_location()
    panel = mounted_panel(trial["binding"], [at.x, at.y, at.z], mount=s.mount)
    key = panel["candidate"]
    (obj,) = [a for a in s.lamps if a.get_actor_label() == _KEY]
    c = obj.get_component_by_class(u.RectLightComponent)
    start = obj.get_actor_location()
    before = dict(
        position=[start.x, start.y, start.z],
        intensity=c.intensity,
        specular=c.get_editor_property("specular_scale"),
    )
    if (
        saved
        or not c.is_visible()
        or not key_match(before, panel["original"])
        or not 0.98 < key["intensity"] / c.intensity < 1.03
        or math.dist(before["position"], key["position"]) > 8
        or math.dist(before["position"], panel["centre"]) < 50
    ):
        raise ValueError("Unverified key change")
    pos = u.Vector(*key["position"])
    turn = u.MathLibrary.find_look_at_rotation(pos, u.Vector(*panel["centre"]))
    s.lease[slot] = (trial["token"], obj, c, start, obj.get_actor_rotation(), c.intensity)
    obj.set_actor_location_and_rotation(pos, turn, False, True)
    c.set_intensity(key["intensity"])
    if (obj.get_actor_location() - pos).length() > 0.0001 or abs(c.intensity - key["intensity"]) > 0.00001:
        raise RuntimeError("Support key did not reach its target")


def light_control(u, s, trial, action):
    """UE-side command. Only the original disposable light in this support view is eligible."""
    b = trial["binding"]
    slot = "_support_bounce_guard"
    saved = s.lease.get(slot)
    if action == "restore" and saved:
        token, c, color, intensity, prior = saved
        if token != trial["token"]:
            raise ValueError("Different live light trial")
        try:
            if "panel" in b:
                _trim_panel(u, s, trial, restore=True)
        finally:
            c.set_light_color(color, True)
            c.set_intensity(intensity)
        if _bounce_read(u, c) != prior:
            raise RuntimeError("Support return light did not reset")
        s.lease.pop(slot, None)
    row = s.row
    if (
        stamp(b) != trial["token"]
        or b["stage"] != s.stage
        or b["dna"] != s.dna
        or b["fields"] != s.version
        or row["view"]["role"] != "support"
        or b["pose"] != stamp([row["raw"], s.body_pose])
        or not verified_row(s, b)
        or not b["trial_only"]
        or b["index"] != 1
    ):
        raise ValueError("Changed Maker support stack")
    (obj,) = [a for a in s.lamps if a.get_actor_label() == _BOUNCE]
    c = obj.get_component_by_class(u.RectLightComponent)
    prior = _bounce_read(u, c)
    if action in ("read", "restore"):
        return prior
    gains = b["gains"]
    if (
        action != "apply"
        or saved
        or prior["specular"] != 0
        or prior["rgb"] != [1.0, 1.0, 1.0]
        or b["light"]["intensity"] != c.intensity
        or not c.is_visible()
        or len(gains) != 3
        or not all(0.5 <= v <= 1.8 for v in gains)
    ):
        raise ValueError("Unverified return lamp or radiance")
    intensity = c.intensity * max(gains)
    if not 0 < intensity <= 12:
        raise ValueError("Return power out of range")
    s.lease[slot] = (trial["token"], c, c.get_light_color(), c.intensity, prior)
    try:
        c.set_light_color(u.LinearColor(*(v / max(gains) for v in gains), 1.0), True)
        c.set_intensity(intensity)
        live = _bounce_read(u, c)
        verify_bounce(b, live, True)
        if "panel" in b:
            _trim_panel(u, s, trial)
        return live
    except BaseException:
        light_control(u, s, trial, "restore")
        raise


def verify_bounce(binding, live, changed):
    gains = binding["gains"] if changed else [1.0, 1.0, 1.0]
    power = binding["light"]["intensity"]
    if (
        not math.isclose(live["intensity"], power * max(gains), abs_tol=0.00001)
        or len(live["rgb"]) != 3
        or live["specular"] != 0
        or not all(math.isclose(x, y / max(gains), abs_tol=0.005) for x, y in zip(live["rgb"], gains))
    ):
        raise ValueError("Different diffuse power, colour or specular")


def measure(trial, display, samples, indices, *, skin=None):
    from copy import deepcopy

    combined = skin is not None
    side = trial["binding"]["side"]
    names = ("cheekL", "underEyeL", "cheekR", "underEyeR", "nose", "upperLip", "lowerLip")
    tests, veto = {}, []
    anchors = ("control", "repeat", "raw", "restored") if combined else ("control", "repeat")
    trimmed = {}
    for anchor in anchors:
        if combined:
            trimmed[anchor] = deepcopy(skin[anchor])
            for site, entry in trimmed[anchor].items():
                if not entry["observed"]:
                    veto.append(anchor + "/skin/" + site + "/unobserved")
                    continue
                entry["rgb"] = [entry["rgb"][j] for j in indices]
                entry["channels"] = {
                    k: compare_codes([v[i] - entry["reference"][i] for v in entry["rgb"][:4]])
                    for i, k in enumerate("RGB")
                }
                for channel, item in entry["channels"].items():
                    if (
                        item["status"] == "regressed"
                        or site in ("cheek" + side, "underEye" + side)
                        and item["status"] != "improved"
                    ):
                        veto.append("/".join((anchor, "skin", site, channel, item["status"])))
        observations = [samples[anchor][j] for j in indices]
        rows = tests[anchor] = {}
        for region in names:
            if not display[region]["observed"] or not all(region in ob for ob in observations):
                raise ValueError("Unobserved support site " + region)
            target = display[region]["reference"]
            rgb = [ob[region]["rgb"] for ob in observations]

            def compare(indices, against):
                result = {}
                for i, channel in enumerate("RGB"):
                    report = compare_codes([rgb[j][i] - target[i] for j in indices])
                    result[channel] = report
                    required = (
                        region in ("cheek" + side, "underEye" + side)
                        or against == "raw"
                        and region in ("lowerLip", "upperLip")
                    )
                    if (
                        report["status"] in ("regressed", "unobserved")
                        or required
                        and report["status"] != "improved"
                    ):
                        veto.append("/".join((anchor, against, region, channel, report["status"])))
                return result

            channels = compare((0, 1, 2, 3), "lip_only" if combined else "original")
            rows[region] = dict(
                reference=target,
                rgb=rgb,
                channels=channels,
                highlight=[v[region]["highlight"] for v in observations],
                fine_rms=[v[region]["fine_rms"] for v in observations],
            )
            if combined:
                rows[region]["vs_original"] = compare((4, 5, 2, 3), "raw")
    return dict(stations=tests, skin_only=trimmed, native_holds=veto, passed_numeric=not veto)


def strict_choice(report):
    """Re-check every declared gate from numeric measurements, independent of status labels."""
    if not (
        report["native_verified"]
        and report["locked_except_lights_and_lips"]
        and report["restored"]
        and not report["applied"]
        and len(report["frames"]) == 8
    ):
        raise ValueError("Require all restored native observations")
    b = report["binding"]
    if report["token"] != stamp(b):
        raise ValueError("Changed light proposal")
    side = b["side"]
    expected = ("cheekL", "underEyeL", "cheekR", "underEyeR", "nose", "upperLip", "lowerLip")
    anchors = {"control", "repeat", "raw", "restored"}
    valid = []
    for mode in ("retained", "reduced"):
        option = report["options"][mode]
        changed = ("candidate", "again") if mode == "retained" else ("reduced", "confirm")
        labels = ("control", "repeat", *changed, "raw", "restored")
        if (
            option["controls"] != b["lips" if mode == "retained" else "reduced"]
            or option["exposure_order"] != ["balanced_bounce_" + k for k in labels]
            or set(option["stations"]) != anchors
            or set(option["skin_only"]) != anchors
        ):
            raise ValueError("Different return-light controls or registrations")
        keep = True
        veto = set()
        for field in ("stations", "skin_only"):
            for anchor, entries in option[field].items():
                for region in expected if field == "stations" else expected[:5]:
                    rec = entries[region]
                    if field == "skin_only" and not rec["observed"]:
                        keep = False
                        veto.add(anchor + "/skin/" + region + "/unobserved")
                        continue
                    if len(rec["rgb"]) != 6 or any(len(v) != 3 for v in rec["rgb"]):
                        raise ValueError("Incomplete paired RGB stations")
                    tests = [("channels", (0, 1, 2, 3))]
                    if field == "stations":
                        tests.append(("vs_original", (4, 5, 2, 3)))
                    for kind, idx in tests:
                        require = (
                            region in ("cheek" + side, "underEye" + side)
                            or kind == "vs_original"
                            and region in expected[-2:]
                        )
                        for i, c in enumerate("RGB"):
                            result = compare_codes([rec["rgb"][j][i] - rec["reference"][i] for j in idx])
                            if result != rec[kind][c]:
                                raise ValueError("Changed support-light sample")
                            if (
                                result["status"] in ("regressed", "unobserved")
                                or require
                                and result["status"] != "improved"
                            ):
                                keep = False
                                patch = (
                                    "skin"
                                    if field == "skin_only"
                                    else "raw"
                                    if kind == "vs_original"
                                    else "lip_only"
                                )
                                veto.add("/".join((anchor, patch, region, c, result["status"])))
        if option["passed_numeric"] != keep or set(option["native_holds"]) != veto:
            raise ValueError("Different acceptance evidence")
        if keep:
            valid.append(mode)
    preferred = valid[0] if valid else None
    if report["eligible"] != preferred or report["passed_numeric"] != bool(valid):
        raise ValueError("Different lighting recommendation")
    return preferred


def noise_veto(report):
    """Only a duplicated one-code under-eye boundary can enter independent review."""
    if strict_choice(report) is not None:
        return None
    option = report["options"]["reduced"]
    if option["passed_numeric"] or not option["native_holds"]:
        return None
    other = "R" if report["binding"]["side"] == "L" else "L"
    region = "underEye" + other
    failed = {}
    for reason in option["native_holds"]:
        anchor, patch, name, c, status = reason.split("/")
        if (
            patch not in ("skin", "lip_only")
            or name != region
            or status != "regressed"
            or anchor not in ("control", "raw", "repeat", "restored")
            or c not in "RGB"
        ):
            return None
        failed.setdefault((anchor, c), set()).add(patch)
    if (
        len({c for anchor, c in failed}) != 1
        or len(failed) >= 4
        or any(methods != {"skin", "lip_only"} for methods in failed.values())
    ):
        return None
    channel = next(iter(failed))[1]
    for anchor, c in failed:
        station = option["stations"][anchor][region]
        skin = option["skin_only"][anchor][region]
        if (
            station["vs_original"][c]["status"] != "within_repeat"
            or skin["native_pixels"] != skin["native_total"]
            or station["rgb"] != skin["rgb"]
            or station["channels"][c]["worst_gain"] != -1.0
            or station["channels"][c]["best_gain"] != -1.0
        ):
            return None
    return region, channel, sorted(a for a, c in failed)


_REPEAT_PAIRS = (
    ("balanced_bounce_raw", "balanced_bounce_restored"),
    ("bounce_control", "bounce_repeat"),
    ("support_control", "support_repeat"),
)


def check_repeat_gate(report):
    pending = noise_veto(report)
    witness = report.get("independent_repeats")
    if not pending or not witness:
        return False
    region, channel, anchors = pending
    if (
        witness["region"] != region
        or witness["channel"] != channel
        or sorted(witness["anchors"]) != anchors
        or witness["pairs"] != [list(v) for v in _REPEAT_PAIRS]
    ):
        return False
    option = report["options"]["reduced"]
    names = set(option["exposure_order"]) | {k for pair in _REPEAT_PAIRS for k in pair}
    if (
        set(witness["frames"]) != names
        or set(witness["receipts"]) != names
        or set(witness["cosmetic_hits"]) != {"support_control", "support_repeat"}
    ):
        return False
    for anchor in anchors:
        w = witness["anchors"][anchor]
        x, y, X, Y = w["rect"]
        size = (X - x) * (Y - y)
        if (
            set(w["samples"]) != names
            or size <= 0
            or any(v["count"] != size for v in w["samples"].values())
            or any(
                v["hits"] != size or v["pixels"] != size or v["affected"]
                for v in witness["cosmetic_hits"].values()
            )
        ):
            return False
        qs = {k: v["quartiles"] for k, v in w["samples"].items()}
        i = "RGB".index(channel)
        values = [v[i] for v in option["stations"][anchor][region]["rgb"]]
        if [qs[k][1] for k in option["exposure_order"]] != values or len(
            {(q[0], q[2]) for q in qs.values()}
        ) != 1:
            return False
        endpoints = {values[0], values[2]}
        if abs(values[0] - values[2]) != 1 or any(
            {qs[a][1], qs[b][1]} != endpoints for a, b in _REPEAT_PAIRS
        ):
            return False
    return True


def review_mode(report, reviewed_token):
    selected = strict_choice(report)
    if reviewed_token is None:
        return selected
    if reviewed_token != report["token"]:
        raise ValueError("The reviewed support trial changed")
    if selected is not None:
        return selected
    return "reduced" if check_repeat_gate(report) else None


def lighting_choice(report, *, reviewed_token=None):
    """Return one previewable treatment for registered support only. No automatic promotion."""
    if report is None:
        return None
    selected = review_mode(report, reviewed_token)
    if selected is None:
        return None
    b = report["binding"]
    reviewed = {}
    if not report["passed_numeric"]:
        reviewed = {
            k: report["frames"][k]
            for k in ("balanced_bounce_control", "balanced_bounce_reduced", "balanced_bounce_restored")
        }
    return dict(
        name=selected,
        trial=dict(binding=b, token=report["token"]),
        controls=report["options"][selected]["controls"],
        index=b["index"],
        original=b["row"],
        version=b["fields"],
        dna=b["dna"],
        proof=stamp(report),
        preview_only=True,
        numeric_acceptance=report["passed_numeric"],
        reviewed_token=reviewed_token,
        reviewed_frames=reviewed,
        strict_holds=report["options"][selected]["native_holds"],
    )


def preview_lighting(u, s, choice, report, adjust, *, restore=False):
    """Apply after the inspected support view and restore before leaving this camera."""
    trial = choice["trial"]
    b = trial["binding"]
    if restore:
        try:
            light_control(u, s, trial, "restore")
        finally:
            if adjust(b["lips"]) != b["layers"]:
                raise RuntimeError("Support lip control was not restored")
        return True
    if not s.iris and not verified_row(s, b):
        raise ValueError("Unexpected support view")
    if choice != lighting_choice(report, reviewed_token=choice.get("reviewed_token")) or s.lease:
        raise ValueError("Unverified support preview or unrestored light")
    mode = choice["name"]
    verify_bounce(b, light_control(u, s, trial, "read"), False)
    try:
        weights = adjust(choice["controls"])
        if weights != b["layers" if mode == "retained" else "reduced_layers"]:
            raise ValueError("Changed support preview layers")
        return light_control(u, s, trial, "apply")
    except BaseException:
        preview_lighting(u, s, choice, report, adjust, restore=True)
        raise
