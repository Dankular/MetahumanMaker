"""Use independent native patches for nasal registration and retain each detector bound."""

import numpy as np

if __package__:
    from . import portrait_registration as registration, portrait_fit_surface as surface
else:
    import portrait_registration as registration
    import portrait_fit_surface as surface


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stations(points):
    """MediaPipe XY at the 1024 camera gate. Left/right here are image sides."""
    p = np.asarray(points, dtype=float)
    _require(
        p.ndim == 2 and len(p) > 327 and p.shape[1] == 2 and np.isfinite(p).all(),
        "Expected dense XY",
    )
    right = (p[263] - p[33]) / 370
    down = right[::-1] * [-1, 1]
    span = np.linalg.norm(right)
    width = np.linalg.norm(p[98] - p[327])
    _require(
        span > 0 and width > 0 and np.dot(p[327] - p[98], right) > 0,
        "Degenerate or flipped nasal landmarks",
    )
    out = dict(root=p[6], tip=p[1], base=p[2])
    for side, outer, inner, sign in (("left", 98, 97, -1), ("right", 327, 326, 1)):
        out[side + ".wing"] = p[outer]
        out[side + ".aperture"] = 0.5 * (p[outer] + p[inner]) - 5.0 * down
        out[side + ".lower"] = p[2] + sign * 0.29 * width / span * right
        for z in (-54, -45, -36):
            out[side + ".groove" + str(z)] = (
                p[2] + sign * 0.53 * width / span * right + z * down
            )
    return out


def _validate(frames):
    _require(
        len(frames) >= 2 and len({f["id"] for f in frames}) == len(frames),
        "Independent exposures required",
    )
    _require(
        all(
            f["camera"] == frames[0]["camera"]
            and f["grey"].shape == frames[0]["grey"].shape
            and f["binding"] == frames[0]["binding"]
            and f["binding"]
            for f in frames
        ),
        "Unregistered controls",
    )
    return [dict(f, points=stations(f["landmarks"])) for f in frames]


def _measure(anchor, pair):
    # Broader context on the weak bridge. Retain the narrow check independently.
    output = {}
    for radius in (12, 24):
        trial = registration.shared_gate(anchor, pair, radius=radius)
        scale = trial["native_scale"]
        rows = {}
        for name, record in trial["samples"].items():
            obs = record["observed"]
            result = rows[name] = dict(observed=obs, stable=False)
            if obs:
                details = [
                    record["motion"][tag] for tag in ("first", "second", "noise")
                ]
                span = max(m["shift_px"] for m in details) * scale
                result.update(
                    shift_native_px=span,
                    stable=span < 0.5,
                    min_correlation=min(m["correlation"] for m in details),
                    detector_drift_px=max(record["drift_px"]),
                )
        output[str(radius)] = rows
    return output


def _status(records):
    keys = set(next(iter(records.values()))["12"])
    result = {}
    for name in sorted(keys):
        checks = [row[name] for trial in records.values() for row in trial.values()]
        measured = [r for r in checks if r["observed"]]
        result[name] = dict(
            attempts=len(checks),
            measured=len(measured),
            stable=all(r["stable"] for r in checks),
            max_shift_native_px=max(
                (r["shift_native_px"] for r in measured), default=None
            ),
            max_detector_drift_px=max(
                (r["detector_drift_px"] for r in measured), default=None
            ),
            min_correlation=min((r["min_correlation"] for r in measured), default=None),
        )
    return result


def repeated(controls, *, other=None):
    """Check all three same-light control anchors. Optionally compare a second camera gate.

    The host binds pose, identity, light, original photograph and visible render
    state into a common non-empty binding. A second gate may change only the
    camera axes and focal length, never the camera origin or the subject.
    """
    _require(len(controls) == 3, "Need control, repeat, and release")
    frames = _validate(controls)
    extra = {}
    if other is not None:
        _require(len(other) == 3, "Need independent second-gate controls")
        others = _validate(other)
        _require(
            others[0]["binding"] == frames[0]["binding"]
            and len({q["id"] for q in frames + others}) == 6,
            "Different matched state or duplicated exposure",
        )
    records = {}
    for i, anchor in enumerate(frames):
        records[str(i)] = _measure(anchor, [frames[(i + j) % 3] for j in (1, 2)])
        if other is not None:
            for name, a, b in (
                ("forward", frames, others),
                ("reverse", others, frames),
            ):
                extra[name + str(i)] = _measure(a[i], [b[i], b[(i + 1) % 3]])
    return dict(
        local=_status(records), shared=_status(extra) if extra else {}, selected=False
    )


def bridge(views, observations, steps_mm):
    """Preserve every original window and reject motion where optics are unstable."""
    _require(set(views) == set(observations), "Missing optical view")
    fit = surface.bridge_windows(views, steps_mm)
    held = {}
    for view, series in observations.items():
        _require(series and all(q["local"] for q in series), "Empty optical sequence")
        for i, record in enumerate(series):
            for scope in ("local", "shared"):
                samples = record[scope]
                if scope == "shared" and not samples:
                    continue
                for tag in ("root", "tip", "base", "left.wing", "right.wing"):
                    if not samples.get(tag, {}).get("stable"):
                        held.setdefault(view, []).append([i, scope, tag])
    return dict(
        interval_mm=fit["interval_mm"],
        supported_mm=fit["supported_mm"],
        held=held,
        eligible_mm=[] if held else fit["supported_mm"],
        selected=False,
    )


def alar(measurements, repeated_check):
    """Retain the signed groove/aperture comparisons from every frozen stencil."""
    summary = {}
    for side in ("left", "right"):
        anchors = measurements[side]
        _require(
            set(anchors) == {"control", "repeat", "candidate", "again", "restored"},
            "Missing alar exposures",
        )
        assessed = summary[side] = {}
        for region in (
            "groove_-54",
            "groove_-45",
            "groove_-36",
            "aperture_60",
            "aperture_75",
        ):
            aperture = region.startswith("aperture")
            source = (
                ("nostril_dark_" + side + "_" + region[-2:]) if aperture else region
            )
            station = side + "." + ("aperture" if aperture else region.replace("_", ""))
            stable = repeated_check["local"][station]["stable"]
            checks = {k: row[source] for k, row in anchors.items()}
            _require(
                all(
                    v["status"]
                    in ("improved", "protected", "regressed", "conflict", "unobserved")
                    for v in checks.values()
                ),
                "Unexpected signed measurement",
            )
            measured = [v for v in checks.values() if v["status"] != "unobserved"]
            held = [
                k
                for k, v in checks.items()
                if v["status"] not in ("improved", "protected")
            ]
            valid = bool(not held and stable)
            assessed[region] = dict(
                stable=stable,
                held=held,
                worst_gain=min((float(v["gain"]) for v in measured), default=None),
                measured=len(measured),
                protected=valid,
                improved=valid
                and all(q["status"] == "improved" for q in checks.values()),
            )
    return dict(sides=summary, selected=False)
