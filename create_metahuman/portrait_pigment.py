"""Fit cosmetics to native landmark curves and measured local contrast.

All face observations are in image pixels. Signed fields use linear RGB on
the neutral 1024 square head UV. No source pixels are painted onto the mesh.
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter

Y = np.array([0.2126, 0.7152, 0.0722])
BROWS = [[70, 63, 105, 66, 107, 46, 53, 52, 65, 55], [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]]
LIDS = [[33, 246, 161, 160, 159, 158, 157, 173, 133], [263, 466, 388, 387, 386, 385, 384, 398, 362]]
LIPS = {
    "lipUpper": (
        [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291],
        [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
    ),
    "lipLower": (
        [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
        [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308],
    ),
}


def brow_evidence(image,p):
    """Look for a local dark band between lighter pixels along the brow, in eye coordinates."""
    from scipy.ndimage import map_coordinates, gaussian_filter
    axis = p[263]-p[33]
    down = axis[::-1]*[-1,1]
    gray = gaussian_filter(np.asarray(image.convert('L'),float),max(.6,.006*np.linalg.norm(axis)))
    def evidence(ids):
        middle = (p[ids[:5]]+p[ids[5:]])/2
        samples = middle[:,None,:]+down*np.arange(-.075,.076,.005)[None,:,None]
        profile = map_coordinates(gray,samples.transpose(2,0,1)[::-1],order=1,mode='nearest')
        contrast = np.minimum(profile[:,:5].mean(1),profile[:,-5:].mean(1))-profile[:,9:22].min(1)
        return float(np.clip((np.median(contrast)-10)/30,0,1))
    return [evidence([70,63,105,66,107,46,53,52,65,55]),
            evidence([300,293,334,296,336,276,283,282,295,285])]


def measure_points(photo, landmarks):
    """Sample each side and each lip against its own neighbouring skin on the primary."""
    p = np.asarray(landmarks)
    if p.ndim != 2 or p.shape[0] < 468 or p.shape[1] < 2:
        raise ValueError('Expected MediaPipe facial landmarks in pixels')
    p = p[:, :2]
    rgb = np.array(photo, dtype="f4")
    axis = p[263] - p[33]
    span = float(np.linalg.norm(axis))
    down = axis[::-1] * [-1, 1]
    if not np.isfinite(p).all() or span < 90:
        raise ValueError("Insufficient landmarks for makeup")
    rows = {}

    def sample(xy):
        return np.stack(
            [
                map_coordinates(
                    c, xy[..., ::-1].transpose(2, 0, 1) - 0.5, order=1, mode="constant", cval=np.nan
                )
                for c in rgb.transpose(2, 0, 1)
            ],
            axis=-1,
        )

    def along(points, offsets):
        return sample(points[:, None, :] + down * np.array(offsets)[None, :, None])

    def add(name, paint, skin, confidence):
        if not (np.isfinite(paint).all() and np.isfinite(skin).all()):
            rows[name] = dict(confidence=0.0, reason="outside frame")
            return
        pigment = np.median(paint.reshape(-1, 3), axis=0)
        nearby = np.median(skin.reshape(-1, 3), axis=0)
        if nearby.min() < 28 or nearby.max() > 249 or pigment.min() < 5:
            confidence = 0
        ratio = (pigment + 4) / (nearby + 4)
        rows[name] = dict(
            rgb=pigment.tolist(),
            skin=nearby.tolist(),
            ratio=ratio.tolist(),
            depth=float(1 - (pigment @ Y) / (nearby @ Y + 1.0e-5)),
            confidence=float(confidence),
        )

    for k, (outer, inner) in LIPS.items():
        a, b = p[outer[2:-2]], p[inner[2:-2]]
        sign = -1 if k == "lipUpper" else 1
        paint = sample(a[:, None, :] + (b - a)[:, None, :] * np.linspace(0.2, 0.72, 7)[None, :, None])
        thickness = float(np.median(np.linalg.norm(a - b, axis=1)))
        add(k, paint, along(a, sign * np.linspace(0.022, 0.042, 6)), min(1.0, thickness / 5))
    evidence = brow_evidence(photo, p)
    for i, side in enumerate("RL"):
        ids = BROWS[i]
        mid = (p[ids[:5]] + p[ids[5:]]) * 0.5
        band = along(mid, np.linspace(-0.036, 0.036, 17))
        darkest = np.argsort(band @ Y, axis=1)[:, :5]
        paint = np.take_along_axis(band, darkest[:, :, None], axis=1)
        add("brow" + side, paint, along(mid, np.linspace(-0.087, -0.062, 6)), evidence[i])
        top = p[LIDS[i][1:-1]]
        strip = along(top, np.linspace(-0.023, -0.003, 10))
        idx = np.argsort(strip @ Y, axis=1)[:, :5]
        line = np.take_along_axis(strip, idx[:, :, None], axis=1)
        top_id, lower_id = [(159, 145), (386, 374)][i]
        opening = np.linalg.norm(p[top_id] - p[lower_id]) / span
        add(
            "liner" + side,
            line,
            along(top, np.linspace(-0.065, -0.047, 6)),
            np.clip((opening - 0.018) / 0.035, 0, 1),
        )
    return rows, p, photo


def gains(name, ref, now):
    """Approximate linear response from local skin-relative ratios. Bound each zone separately."""
    if min(ref["confidence"], now["confidence"]) < 0.2:
        return None, "unreliable or occluded"
    if name.startswith("lip"):
        log = np.log(np.asarray(ref["ratio"]) / np.asarray(now["ratio"]))
        # Bound tonal depth and chroma separately to limit the response to cast shadows.
        depth = log @ Y
        shift = log - depth + np.clip(depth, -0.59, 0.18)
        gain = np.expm1(shift * 1.38).clip(-0.68, 0.2)
    else:
        delta = np.log(np.asarray(ref["ratio"]) / np.asarray(now["ratio"]))
        if name.startswith("brow"):
            gain = np.expm1(delta * 0.65).clip(-0.24, 0.15)
        else:
            # Correct the colour cast without bleaching the lash roots.
            gain = np.expm1(delta * 0.8).clip(-0.45, 0.0)
    if np.max(abs(gain)) < 0.035:
        return None, "within tolerance"
    return gain, None


def eye_axes(p, side):
    a, b = (33, 133) if side == "R" else (263, 362)
    outward = p[a] - p[b]
    up = outward[::-1] * ([-1, 1] if side == "R" else [1, -1])
    return p[a], np.stack([outward, up])


def wing(photo, p, side):
    """Measure the dark component connected to the upper outer corner in eye-width units."""
    from scipy.ndimage import label

    origin, axes = eye_axes(p, side)
    x, y = np.meshgrid(np.arange(-20, 94) / 200.0, np.arange(-40, 77) / 200.0)
    xy = origin + np.stack([x, y], 2) @ axes
    gray = np.asarray(photo.convert("L"), dtype="f4")
    samples = map_coordinates(gray, xy[:, :, ::-1].transpose(2, 0, 1) - 0.5, order=1, mode="constant", cval=255)
    local_level = float(np.percentile(samples, 86))
    dark = np.clip((0.65 - samples / max(25.0, local_level)) / 0.35, 0, 1)
    # A dark background can touch the temple; require lighter skin below the stroke.
    supported = np.median(samples[:8], axis=0) > local_level * 0.53
    eligible = (x < 0.045) | supported[None, :]
    labels, n = label((dark > 0.25) & eligible & (y > -0.055), np.ones((3, 3)))
    anchor = (abs(x) < 0.04) & (y >= -0.035) & (y < 0.27)
    hits = np.bincount(labels[anchor], minlength=n + 1)
    hits[0] = 0
    selected = (labels == hits.argmax()) if hits.max() > 15 else np.zeros_like(anchor)
    use = selected & (x > 0.035) & (y > -0.025)
    length = float(x[use].max()) if use.any() else 0.0
    area = float(use.sum()) / 40000.0
    if length < 0.08 or area < 0.003 or local_level > 248 or local_level < 42:
        return np.zeros_like(dark), dict(extent=0.0, area=0.0, contrast=0.0)
    # Retain soft edges and tapered width. No source pixels are exported.
    result = gaussian_filter(selected * dark, 1.3) * np.clip((x + 0.08) / 0.10, 0.0, 1.0)
    return result, dict(extent=length, area=area, contrast=float(dark[use].mean()))


def wing_difference(ref, current):
    """Avoid darkening a shape that is already present in the native render."""
    return np.clip(ref - 0.88 * current, 0, 1)


def _smooth(x):
    a = np.clip(x, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def _line(curve, x):
    order = np.argsort(curve[:, 0])
    return np.interp(x, curve[order, 0], curve[order, 1])


def vermilion(curves):
    """Feather inwards from the actual outer lip contour, fading into the existing seal."""
    x, y = np.arange(1024) + 0.5, (np.arange(1024) + 0.5)[:, None]
    upper, lower = curves["upper"], curves["lower"]
    top, bot = _line(upper, x), _line(lower, x)
    seal = []
    for part in ["upper", "lower"]:
        edge = np.vstack([upper[[np.argmin(upper[:, 0]), np.argmax(upper[:, 0])]], curves[part + "_seal"]])
        seal.append(_line(edge, x))
    between = (x >= upper[:, 0].min()) & (x <= upper[:, 0].max())
    inside = between * _smooth((y - top) / 1.85) * _smooth((bot - y) / 1.85)
    return dict(
        lipUpper=inside * _smooth((seal[0] + 2.0 - y) / 3.3),
        lipLower=inside * _smooth((y - seal[1] + 2.0) / 3.3),
    )


def eyeliner(curves, side, reference, observed):
    """Fit one contiguous tapered stroke. Stray lashes cannot create a second wing."""
    edge, lid = curves["edge" + side], curves["lid" + side]
    outer, inner = (lid[:, 0].max(), lid[:, 0].min()) if side == "L" else (lid[:, 0].min(), lid[:, 0].max())
    width = abs(outer - inner)
    x, y = np.arange(1024) + 0.5, (np.arange(1024) + 0.5)[:, None]
    t = (x - inner) / (outer - inner)
    y0 = _line(lid, x)
    y1 = _line(edge, x)
    ok = reference["area"] >= 0.003
    extent = np.clip(reference["extent"], 0.08, 0.32) if ok else 0.0
    # A distant, foreshortened eye can project multiple lashes as an implausibly wide wing.
    volume = min(0.15, reference["area"] / max(0.01, reference["extent"]))
    thickness = np.clip(0.033 + volume * 0.51, 0.035, 0.108) if ok else 0.035
    height = (0.115 + 0.28 * volume) * width
    width_at = width * thickness * _smooth((t + 0.03) / 0.56) * (0.42 + 0.58 * _smooth((t - 0.37) / 0.53))
    low = y0 + 0.7
    high = np.minimum(y1, y0 - 1.0) - width_at
    if ok:
        # Join the native lash root into a single smooth, upward sweep and pointed tip.
        junction = 0.82
        xj = inner + junction * (outer - inner)
        top_j = float(_line(edge, xj) - width * thickness * 0.90)
        bottom_j = float(_line(lid, xj) + 0.65)
        tip = float(_line(lid, outer) - height)
        u = np.clip((t - junction) / (1.0 + extent - junction), 0.0, 1.0)
        cap = (1.0 - u) ** 2 * top_j + 2.0 * u * (1.0 - u) * (top_j + width * 0.066) + u * u * tip
        floor = (1.0 - u) ** 2 * bottom_j + 2.0 * u * (1.0 - u) * (bottom_j + width * 0.080) + u * u * tip
        link = _smooth((t - 0.79) / 0.125)
        high = high * (1 - link) + cap * link
        low = low * (1 - link) + floor * link
    alpha = _smooth((y - high + 0.47) / 1.32) * _smooth((low + 0.55 - y) / 1.30) * _smooth((t - 0.012) / 0.16)
    alpha *= t < 1.0 + extent
    tail = _smooth((t - 0.855) / 0.17) if ok else np.zeros_like(t)
    return (
        alpha * (1 - tail),
        alpha * tail,
        dict(
            taper_extent=float(extent),
            max_thickness=float(thickness),
            prior_extent_error=float(observed["extent"] - reference["extent"]),
        ),
    )


def neutral_brow(base, curve):
    """Estimate the skin above and below the brow. Remove only measured pigment outliers."""
    x, y = np.arange(1024) + 0.5, (np.arange(1024) + 0.5)[:, None]
    centre = _line(curve, x)
    width = np.ptp(curve[:, 0])
    t = (x - curve[:, 0].min()) / width
    dy = (y - centre) / width
    support = (
        _smooth((t + 0.04) / 0.105)
        * _smooth((1.01 - t) / 0.18)
        * _smooth((dy + 0.106) / 0.058)
        * _smooth((0.167 - dy) / 0.063)
    )

    def curb(a, b):
        yy = centre[:, None] + width * np.linspace(a, b, 13)[None, :]
        xx = np.broadcast_to(x[:, None], yy.shape)
        band = np.stack(
            [
                map_coordinates(c, [yy - 0.5, xx - 0.5], order=1, mode="nearest")
                for c in base.transpose(2, 0, 1)
            ],
            -1,
        )
        return gaussian_filter(np.median(band, axis=1), (5.0, 0))

    above, below = curb(-0.17, -0.115), curb(0.18, 0.22)
    a = np.clip((dy + 0.143) / 0.34, 0.0, 1.0)[:, :, None]
    nearby = above * (1.0 - a) + below * a
    dark = (nearby[:, :, 1] - base[:, :, 1]) / np.maximum(0.05, nearby[:, :, 1])
    red = (base[:, :, 0] / np.maximum(0.05, base[:, :, 1])) / (
        nearby[:, :, 0] / np.maximum(0.05, nearby[:, :, 1])
    ) - 1.0
    evidence = gaussian_filter(_smooth((np.maximum(dark, red) - 0.045) / 0.14), 1.25)
    weight = evidence * support
    delta = nearby - base
    # Retain high-frequency skin detail, but do not transfer a second eyebrow below the groom.
    delta = 0.93 * delta + 0.07 * gaussian_filter(delta, (1.0, 1.0, 0.0))
    return weight, np.clip(delta, -0.14, 0.28) * weight[:, :, None] * 0.95


def lip_feedback(reference, measured, prior):
    if min(reference["confidence"], measured["confidence"]) < 0.2:
        raise ValueError("Insufficient vermilion data")
    rgb = np.log((np.asarray(reference["rgb"]) + 4) / (np.asarray(measured["rgb"]) + 4))
    ratio = np.log(np.asarray(reference["ratio"]) / np.asarray(measured["ratio"]))
    residual = 0.68 * rgb + 0.32 * ratio
    # An exposure-only adjustment would miss excess red in the live skin response.
    transmission = (1 + np.asarray(prior)) * np.exp(2.15 * residual)
    return np.clip(transmission, 0.14, 1.10) - 1.0


LOWER = {"R": [33, 7, 163, 144, 145, 153, 154, 155, 133], "L": [263, 249, 390, 373, 374, 380, 381, 382, 362]}


def probe(photo, p, side):
    """Sample seven sections per eye, from the outer to the inner canthus."""
    origin, axes = eye_axes(p, side)
    width = float(np.linalg.norm(axes[0]))
    lower = p[LOWER[side][1:-1]]
    separation = float(np.linalg.norm(p[LOWER[side][4]] - p[159 if side == "R" else 386]) / max(1.0, width))
    if width < 72 or separation < 0.105:
        return dict(skip="low eye resolution or closed aperture", width_px=width)
    gray = np.asarray(photo.convert("L"), dtype="f4")
    offsets = np.r_[np.linspace(0.019, 0.059, 10), np.linspace(0.095, 0.135, 7), np.linspace(0.18, 0.22, 7)]
    sample = lower[:, None, :] - offsets[None, :, None] * axes[1]
    levels = map_coordinates(gray, sample.transpose(2, 0, 1)[::-1] - 0.5, order=1, mode="constant", cval=np.nan)
    if not np.isfinite(levels).all():
        return dict(skip="cropped eye")
    line = np.median(levels[:, :10], axis=1)
    adjacent = np.median(levels[:, 10:17], axis=1)
    skin = np.median(levels[:, 17:], axis=1)
    usable = (skin > 40) & (skin < 246) & (line > 6)
    if usable.sum() < 5:
        return dict(skip="dark shadow or clipped eye")
    # Require local contrast. A broad socket shadow alone is insufficient.
    depth = np.where(usable, 1.0 - (line + 3) / (0.60 * adjacent + 0.40 * skin + 3), 0.0)
    position = (origin - lower) @ axes[0] / width**2
    tail, wing_info = wing(photo, p, side)

    def height(a, b):
        xx = np.arange(-20, 94) / 200.0
        section = tail[:, (xx > a * wing_info["extent"]) & (xx < b * wing_info["extent"])]
        return float((section.sum(1) @ (np.arange(-40, 77) / 200.0)) / max(0.001, section.sum()))

    wing_info["rise"] = height(0.73, 0.92) - height(0.24, 0.43)
    return dict(
        width_px=width, position=position.tolist(), depth=depth.tolist(), usable=usable.tolist(), wing=wing_info
    )


def fit(reference, render):
    """Return bounded local absorption and optional measured wing lift."""
    if reference.get("skip") or render.get("skip"):
        why = reference.get("skip") or render["skip"]
        return dict(skip=why), dict(skip=why)
    goal, seen = [np.array(r["depth"]) for r in (reference, render)]
    valid = np.array(reference["usable"]) & render["usable"]
    ratio = (1 - goal) / np.maximum(0.15, 1 - seen)
    amount = np.clip(1.0 - ratio**2.25, 0.0, 0.78)
    amount = np.where(valid & (goal > 0.105) & (goal - seen > 0.052), amount, 0.0)
    # Isolated lashes or medial tear duct shadow cannot support a stroke.
    amount[-1] = 0.0
    if not ((amount[1:] > 0) & (amount[:-1] > 0)).any():
        lower = dict(skip="no adjacent lower liner deficit")
    else:
        lower = dict(absorption=amount.tolist(), position=reference["position"])
    a, b = reference["wing"], render["wing"]
    thickness = a["area"] / max(0.01, a["extent"])
    missing = a["rise"] - b["rise"]
    if not (0.10 <= a["extent"] <= 0.36 and a["contrast"] > 0.50 and 0.025 < thickness < 0.18):
        sweep = dict(skip="wing obscured, broad or disconnected")
    elif a["rise"] < 0.026 or missing < 0.014:
        sweep = dict(skip="no supported rise deficit")
    else:
        sweep = dict(
            lift=float(np.clip(0.82 * missing, 0.014, 0.052)),
            width=float(np.clip(thickness / 0.095, 1.04, 1.25)),
        )
    return lower, sweep


def coords(curves, side):
    x = np.arange(1024) + 0.5
    lens = curves["lid" + side][:, 0]
    width = np.ptp(lens)
    if not 50 <= width <= 145:
        raise ValueError("Unexpected native eye scale")
    t = (lens.max() - x) / width if side == "L" else (x - lens.min()) / width
    return x, x[:, None], t, width


def lower_mask(curves, side, fit):
    x, y, t, w = coords(curves, side)
    # The complete margin from inner lid to outer eyelid edge is reserved, plus
    # a texel for linear filtering. Nothing is projected onto the eyeball.
    edge = np.maximum(_line(curves["low" + side], x), _line(curves["outer" + side], x))
    d = y - edge
    positions = np.array(fit["position"])
    order = np.argsort(positions)
    absorption = np.interp(t, positions[order], np.array(fit["absorption"])[order])
    fade = _smooth((t - 0.026) / 0.080) * _smooth((0.89 - t) / 0.18)
    distance = (d - 1.0 - 0.016 * w) / (0.018 * w)
    soft = 0.76 * np.exp(-0.5 * distance**2) + 0.24 * np.exp(-0.5 * (distance / 1.94) ** 2)
    return soft * _smooth((d - 1.0) / 1.35) * fade * absorption * (d < 0.115 * w)


def sweep_field(curves, side, fit, prior, old, base):
    """Crossfade only the outer wing. Preserve its V3 root at the actual canthus."""
    x, y, t, w = coords(curves, side)
    _, alpha, shape = eyeliner(curves, side, prior["reference"], prior["observed"])
    extent = shape["taper_extent"]
    if extent < 0.08:
        raise ValueError("Missing supported V3 wing")
    beyond = (
        (x - curves["outer" + side][:, 0].max()) if side == "L" else (curves["outer" + side][:, 0].min() - x)
    )
    u = np.clip(-t / extent, 0, 1)
    mid = (y * alpha).sum(0) / np.maximum(0.00001, alpha.sum(0))
    mid -= w * fit["lift"] * _smooth(u)
    radius = 0.5 * alpha.sum(0) * fit["width"]
    soft = _smooth((radius - abs(y - mid) + 1.55) / 3.1)
    soft *= _smooth((1.0 - u) / 0.14)
    absorb = np.minimum(base * np.array([0.984, 0.952, 0.875]), np.maximum(base - 0.009, 0))
    target = -soft[:, :, None] * absorb
    # Entire change lies past the outer native eyelid boundary.
    blend = _smooth((beyond - 1.0) / (0.064 * w))[None, :, None]
    return np.where(blend > 0, old + (target - old) * blend, old).astype("f4")


def _corner_levels(image, points, lip):
    """Track the dark quartile within each lip half near the commissure, excluding the gap."""
    gray = np.asarray(image, dtype="f4") @ Y
    outer, inner = LIPS[lip]
    levels = {}
    for side, indices in (("R", [1, 2]), ("L", [-3, -2])):
        a, b = points[outer][indices], points[inner][indices]
        xy = a[:, None, :] + (b - a)[:, None, :] * np.linspace(0.12, 0.75, 12)[None, :, None]
        samples = map_coordinates(gray, xy.transpose(2, 0, 1)[::-1] - 0.5, order=1, mode="nearest")
        levels[side] = float(np.percentile(samples, 25))
    return levels


def _lip_weight(target, prior, seen, v1, v2, corners, corner_target):
    """Fit the material's measured RGB response, and independently bound both corner shadows."""
    g = np.asarray(v2, float)
    if not (np.all(g > -0.99) and np.all(g < 1.0)):
        raise ValueError("Invalid trial transfer")
    previous = np.array(prior["rgb"], float)
    current = np.array(seen["rgb"], float)
    goal = np.array(target["rgb"], float)
    # Estimate the local tone curve per channel with two known pigment strengths.
    step = np.log1p(g) - np.log1p(v1)
    exponent = np.divide(np.log((current + 4) / (previous + 4)), step, out=np.ones(3), where=abs(step) > 0.04)
    exponent = np.clip(exponent, 0.45, 1.95)
    weights = np.linspace(0.0, 1.0, 1001)
    ratio = ((1.0 + weights[:, None] * g) / (1.0 + g)) ** exponent
    predicted = (current + 4) * ratio - 4
    errors = np.abs(predicted - goal)
    # A good centre fit may still leave one corner almost black.
    corner_ratio = ratio @ Y
    floor = np.ones_like(weights, dtype=bool)
    for side in "LR":
        if corner_target[side] > 15:
            floor &= (corners[side] + 4) * corner_ratio - 4 >= 0.70 * corner_target[side]
    # A continuous penalty avoids switching the entire lip when one corner sample changes slightly.
    cost = np.max(errors, axis=1) ** 2 + np.mean(errors, axis=1) ** 2
    for side in "LR":
        cost += (
            2.1 * np.maximum(0.0, 0.70 * corner_target[side] - ((corners[side] + 4) * corner_ratio - 4)) ** 2
        )
    index = int(cost.argmin())
    return float(weights[index]), dict(
        predicted_rgb=predicted[index].round(2).tolist(),
        target_rgb=goal.tolist(),
        observed_rgb=current.tolist(),
        corners=corners,
        corner_target=corner_target,
        predicted_corners={s: round((corners[s] + 4) * float(corner_ratio[index]) - 4, 2) for s in "LR"},
        both_corners_supported=bool(floor[index]),
    )

def observe(photo, landmarks):
    """Single real exposure. Return observations only, never the source picture."""
    import json
    try:
        records, p, source = measure_points(photo, landmarks)
    except ValueError as exc:
        return dict(status='held', reason=str(exc))
    eyes = {}
    for side in 'LR':
        origin, axes = eye_axes(p, side)
        if np.linalg.norm(axes[0]) < 22 or not np.isfinite(axes).all():
            eyes[side] = dict(skip='insufficient eye width')
            continue
        _, records['wing'+side] = wing(source,p,side)
        eyes[side] = probe(source,p,side)
    # This crosses the worker boundary. Reject NaN and keep the two sides separate.
    return json.loads(json.dumps(dict(status='observed', regions=records, eyes=eyes),
        allow_nan=False,default=lambda value: value.tolist()))


def native_curves(uv, d, *, lower=True):
    """Bind installed template landmark IDs to this head's own bottom-up vertex UVs."""
    uv = np.array(uv, dtype=float, copy=True)
    if uv.shape!=(24049,2) or not np.isfinite(uv).all():
        raise ValueError('Expected native LOD0 face coordinates')
    uv[:,1] = 1.-uv[:,1]
    uv *= 1024.
    def curve(name):
        ids = np.asarray(d[name]["vIDs"])
        if (ids.ndim!=1 or not ids.size or ids.dtype.kind not in 'ui' or
                ids.min()<0 or ids.max()>=len(uv)):
            raise ValueError('Invalid native landmarks for '+name)
        return uv[ids]

    result = {}
    for part in ("upper", "lower"):
        curves = [curve("crv_lip_" + part + "_outer_" + s) for s in "rl"]
        if part == "upper":
            curves.extend(curve("crv_lip_philtrum_" + s) for s in "rl")
        result[part] = np.vstack(curves)
        result[part + "_seal"] = uv[d["inner_lips"][part + "lip_zipper"]]
    for side, full in [("L", "left"), ("R", "right")]:
        result["lid" + side] = curve("crv_eyelid_upper_" + side.lower())
        result["edge" + side] = curve("crv_outer_eyelid_edge_" + full + "_upper")
        result["brow" + side] = curve("brow_middle_line_" + side.lower())
        if lower:
            result["low"+side] = curve("crv_eyelid_lower_"+side.lower())
            result["outer"+side] = curve("crv_outer_eyelid_edge_"+full+"_lower")
    return result


def calibrate(base, curves, reference, observed, previous):
    """Calibrate per-zone signed linear pigment against a matched neutral trial."""
    base = np.asarray(base)
    if base.shape!=(1024,1024,3) or not np.isfinite(base).all():
        raise ValueError('Missing neutral colour atlas')
    ref,p,photo = reference
    measured,q,render = observed
    ref, measured = ref.copy(), measured.copy()
    masks = vermilion(curves)
    fields = {}
    regions = {}
    for name, mask in masks.items():
        if min(ref[name]["confidence"], measured[name]["confidence"]) < 0.2:
            regions[name] = dict(reference=ref[name], observed=measured[name], skip="unreliable lip", texels=0)
            continue
        gain = lip_feedback(ref[name], measured[name], previous.get(name,{}).get("gain", [0.0, 0.0, 0.0]))
        fields[name] = mask[:, :, None] * base * gain
        regions[name] = dict(reference=ref[name], observed=measured[name], gain=gain.tolist())
    for side in "LR":
        liner, tail, brow = [k + side for k in ("liner", "wing", "brow")]
        _, ref[tail] = wing(photo, p, side)
        _, measured[tail] = wing(render, q, side)
        masks[liner], masks[tail], fit = eyeliner(curves, side, ref[tail], measured[tail])
        observed = np.maximum(0.5, measured[liner].get("rgb", [1.0] * 3))
        desired = np.array(ref[liner].get("rgb", [1.0] * 3))
        absorption = (1.0 - np.power(np.clip(desired / observed, 0.001, 1.0), 2.1)).clip(0.82, 0.98)
        neutral = np.array([0.984, 0.952, 0.875])
        absorption = np.maximum(absorption, neutral)
        if ref[tail]["extent"] == 0:
            # A bare eyelid or a subtle lash root does not support heavy eyeliner.
            absorption *= np.clip((ref[liner].get("depth", 0.0) - 0.24) / 0.42, 0.0, 1.0)
            if not np.any(absorption):
                masks[liner][:] = 0.0
        if measured[liner]["confidence"] < 0.2 or ref[liner]["confidence"] < 0.2:
            masks[liner][:] = 0.0
        for key in (liner, tail):
            regions[key] = dict(reference=ref[key], observed=measured[key], fit=fit)
            fields[key] = -masks[key][:, :, None] * np.maximum(0.0, np.minimum(base - 0.009, base * absorption))
        masks[brow], fields[brow] = neutral_brow(base, curves[brow])
        regions[brow] = dict(reference=ref[brow], observed=measured[brow], method="remove_baked_pigment")
        if ref[brow]["confidence"] < 0.2:
            masks[brow][:] = 0.0
    for key in fields:
        if np.count_nonzero(masks[key]>.08)<12:
            regions[key].update(skip='insufficient observed support',texels=0)
            fields[key] = np.zeros_like(base)
    return masks, fields, regions


def lid_finish(base, curves, reference, observed, inherited, plan):
    """Measure the lower lash line and replace only a supported existing wing."""
    _,p,photo = reference
    _,q,render = observed
    result = {}
    evidence = {}
    for side in "LR":
        ref = probe(photo, p, side)
        current = probe(render, q, side)
        evidence[side] = dict(reference=ref, render=current)
        lower, sweep = fit(ref, current)
        line, tail, wing = "lower" + side, "sweep" + side, "wing" + side
        plan["regions"][line] = lower
        plan["regions"][tail] = sweep
        if "skip" not in lower:
            mask = lower_mask(curves, side, lower)
            if np.count_nonzero(mask > 0.035) < 18:
                lower["skip"] = "insufficient lower eyeliner support"
            else:
                result[line] = -mask[:, :, None] * np.maximum(base - 0.012, 0) * np.array([1.0, 0.958, 0.86])
                if np.any((mask > 0) & np.any(inherited.get("liner" + side, np.zeros(3)) != 0, axis=-1)):
                    raise ValueError("Lower pigment overlaps upper liner")
        if wing not in inherited:
            sweep["skip"] = "no prior wing"
        if "skip" not in sweep:
            result[tail] = sweep_field(curves, side, sweep, plan["regions"][wing], inherited[wing], base)
    return result, evidence


def field_file(path,field):
    """Uncompressed half-float RGB for the UE material's linear delta samplers."""
    import struct
    field = np.asarray(field)
    if (field.ndim!=3 or field.shape[2]!=3 or min(field.shape[:2])<=0
            or not np.isfinite(field).all() or abs(field).max()>65504):
        raise ValueError('Expected finite half-float RGB')
    h,w,_ = field.shape
    def attr(name,kind,val):
        return name+b'\0'+kind+b'\0'+struct.pack('<I',len(val))+val
    box = struct.pack('<iiii',0,0,w-1,h-1)
    channels = b''.join(c+b'\0'+struct.pack('<iB3xii',1,0,1,1) for c in (b'B',b'G',b'R'))+b'\0'
    header = (struct.pack('<II',20000630,2)+attr(b'channels',b'chlist',channels)
              +attr(b'compression',b'compression',b'\0')+attr(b'dataWindow',b'box2i',box)
              +attr(b'displayWindow',b'box2i',box)+attr(b'lineOrder',b'lineOrder',b'\0')
              +attr(b'pixelAspectRatio',b'float',struct.pack('<f',1.))
              +attr(b'screenWindowCenter',b'v2f',b'\0'*8)
              +attr(b'screenWindowWidth',b'float',struct.pack('<f',1.))+b'\0')
    with path.open('wb') as stream:
        stream.write(header)
        stream.write((len(header)+h*8+np.arange(h,dtype='<u8')*(8+w*6)).tobytes())
        for i,line in enumerate(field):
            stream.write(struct.pack('<ii',i,w*6))
            stream.write(line.T[::-1].astype('<f2').tobytes())
