"""Verify an oblique fold at two fixed spatial supports in separate exposures.

The two footprints approximate half a source pixel and one source pixel at the
native gate. Every tap, reference, threshold and station is fixed before the
trial. No interpolation between exposures or replacement of a failed raw test.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, uniform_filter

if __package__:
    from . import portrait_jaw as jaw
else:
    import portrait_jaw as jaw


TAGS = ("control", "repeat", "candidate", "again", "restored")


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def protocol(*, size, width, stations):
    """Return a serializable precommitment. Coordinates refer to the unscaled photograph."""
    _check(
        isinstance(width, int) and isinstance(size, int) and width == 400 and size >= 4.5 * width,
        "Require a supersampled oblique gate",
    )
    scale = size / width
    widths = [int(2 * np.floor(f * scale / 2) + 1) for f in (0.5, 1.0)]
    _check(widths[0] >= 3 and widths[0] < widths[1], "Insufficiently distinct apertures")
    counts = {"guard": 0, "target": 0, "withheld": 0}
    for key, q in stations.items():
        centre = jaw.fit._array(q["centre"], (2,))
        ref, noise = jaw.fit._array([q["reference"], q["noise"]], (2,))
        _check(
            isinstance(key, str)
            and q["mode"] in counts
            and np.all(centre > [3.0, 34.0])
            and np.all(centre < [width - 3.0, width - 34.0])
            and abs(ref - centre[1]) <= 10.0
            and noise >= 0.25,
            "Invalid oblique station",
        )
        counts[q["mode"]] += 1
    _check(
        counts["target"] >= 2 and counts["withheld"] >= 2 and counts["guard"] >= 1,
        "Missing measured targets, control or withheld strip",
    )
    return dict(
        size=size,
        width=width,
        scale=scale,
        apertures=widths,
        stations=stations,
        tags=list(TAGS),
        red_min=65,
        blue_margin=7,
        green_margin=-2,
        minimum_depth=6.0,
        max_spread=3.5,
        sample_px=0.25,
        release_floor=0.25,
    )


def _strip(rgb, centre, scale, width):
    """Sample the source-registered strip using a square native-pixel footprint."""
    along = np.linspace(-32.0, 32.0, 257)
    dx, dy = np.meshgrid([-1.0, 0.0, 1.0], along, indexing="ij")
    xx = (centre[0] + dx) * scale - 0.5
    yy = (centre[1] + dy) * scale - 0.5
    radius = width // 2
    x0 = int(np.floor(xx.min())) - radius
    y0 = int(np.floor(yy.min())) - radius
    x1 = int(np.ceil(xx.max())) + radius + 1
    y1 = int(np.ceil(yy.max())) + radius + 1
    _check(x0 >= 0 and y0 >= 0 and x1 <= len(rgb) and y1 <= len(rgb), "Truncated fold patch")
    patch = rgb[y0:y1, x0:x1, :3].astype(float)
    if width > 1:
        patch = uniform_filter(patch, size=(width, width, 1))
    return np.stack(
        [map_coordinates(patch[:, :, k], [yy - y0, xx - x0], order=1) for k in range(3)], axis=-1
    )


def _trough(line, rule):
    r, g, b = line.T
    skin = (r > rule["red_min"]) & (r > b + rule["blue_margin"]) & (r > g + rule["green_margin"])
    lum = gaussian_filter1d(line @ [0.299, 0.587, 0.114], 3.2)
    creases = []
    for i in np.flatnonzero((lum <= np.roll(lum, 1)) & (lum < np.roll(lum, -1))):
        if abs(i - len(line) // 2) > 40:
            continue
        depth = min(lum[i - 20 : i - 12].mean(), lum[i + 12 : i + 20].mean()) - lum[i]
        if depth > rule["minimum_depth"]:
            creases.append(dict(index=int(i), depth=float(depth), veto=int((~skin[i - 20 : i + 21]).sum())))
    good = [c for c in creases if not c["veto"]]
    return dict(peak=good[0]["index"] if len(good) == 1 else None, creases=creases)


def observe(rgb, rule):
    """Measure raw, half-pixel and full-pixel troughs at identical centres."""
    _check(
        rule == protocol(size=rule["size"], width=rule["width"], stations=rule["stations"]),
        "Changed measurement protocol",
    )
    raw = np.asarray(rgb)
    _check(
        raw.dtype == np.uint8 and raw.shape == (rule["size"], rule["size"], 3),
        "Require the original native RGB frame",
    )
    out = {}
    for aperture in [1, *rule["apertures"]]:
        row = out[str(aperture)] = {}
        for key, q in rule["stations"].items():
            lines = _strip(raw, q["centre"], rule["scale"], aperture)
            taps = [_trough(line, rule) for line in lines]
            loc = [t["peak"] for t in taps]
            y = None
            if None not in loc and np.ptp(loc) * rule["sample_px"] <= rule["max_spread"]:
                y = float(q["centre"][1] + (loc[1] - 128) * rule["sample_px"])
            row[key] = dict(y=y, taps=taps)
    return out


def assess(rule, captures, readings):
    """Keep the original veto and require both independent scales to pass."""
    _check(
        rule == protocol(size=rule["size"], width=rule["width"], stations=rule["stations"])
        and len(captures) == len(readings) == 5
        and len({c["id"] for c in captures}) == 5
        and all(
            c["camera"]["role"] == "oblique"
            and all(c[k] == captures[0][k] for k in ("camera", "light", "pose", "quality", "optical"))
            for c in captures
        ),
        "Different pose, camera, treatment or exposure set",
    )
    results = {}
    for width in [1, *rule["apertures"]]:
        samples = {}
        releases = []
        missing = []
        for key, q in rule["stations"].items():
            xs = [item[str(width)][key]["y"] for item in readings]
            if None in xs:
                missing.append(key)
            elif abs(xs[-1] - xs[0]) > max(rule["release_floor"], abs(xs[0] - xs[1])):
                releases.append(key)
            samples[key] = dict(
                reference=q["reference"],
                floor=q["noise"],
                target=q["mode"] != "guard",
                **dict(zip(TAGS, xs)),
            )
        audit = jaw.assess("oblique", captures[:4], samples)
        results[str(width)] = dict(
            samples=samples,
            assessment=audit,
            missing=missing,
            release_failed=releases,
            passed=bool(audit["visual_review"] and not missing and not releases),
        )
    return dict(
        raw=results["1"],
        footprints={str(w): results[str(w)] for w in rule["apertures"]},
        both_supported=all(results[str(w)]["passed"] for w in rule["apertures"]),
        selected=False,
        applied=False,
    )
