"""Pair a visible lock with its hidden control, using identical exterior matte support."""
import numpy as np

if __package__:
    from .portrait_temple import _check, _frame
else:
    from portrait_temple import _check, _frame


TAGS = ("control", "repeat", "hidden", "bare", "candidate", "again", "restored")


def sample(image, anchors, rows, *, pitch=0.001):
    """Sample the same roll-corrected lines in every exposure in native pixels."""
    centre, frame = _frame(anchors)
    _check(image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8 and
           0.0005 <= pitch <= 0.004, "Native RGB exposure required")
    x = np.arange(.08, 1.12, pitch)
    levels = np.asarray([r["level"] for r in rows], dtype=float)
    xy = np.stack(np.meshgrid(x, levels), axis=-1)
    u, v = np.rint(centre + xy @ frame).astype(int).transpose(2, 0, 1)
    _check(u.min() >= 0 and v.min() >= 0 and u.max() < image.shape[1] and v.max() < image.shape[0],
           "Temple edge clipped by camera")
    return image[v, u].astype(float), x


def _visible(signal, x, mask):
    w = np.where(mask & (signal > 12.), signal, 0.)
    # A few isolated flyaway pixels cannot establish the three envelope stations.
    if np.count_nonzero(w) < 6:
        return None
    y = np.interp([.08, .5, .92], np.cumsum(w) / w.sum(), x)
    return dict(x=y.tolist(), spread=float(y[2]-y[0]), contrast=float(w.sum() * (x[1]-x[0])))


def _judge(stations, target, key, index, resolution):
    def value(tag):
        row = stations[tag][key]
        return row if index is None else row[index]
    baseline = [value(k) for k in ("control", "repeat", "restored")]
    trial = [value(k) for k in ("candidate", "again")]
    floor = max(np.ptp(baseline), np.ptp(trial), resolution)
    loss = lambda v: abs(v-target)
    gain = min(map(loss,baseline)) - max(map(loss,trial))
    status = "improved" if gain > floor else "regressed" if gain < -floor else "within_repeat"
    return dict(before=baseline, after=trial, target=target, floor=float(floor),
                gain=float(gain), status=status)


def assess(samples, x, anchors, rows, photo):
    """The photo requires a cumulative 101-point matte at each station.

    Projected root hair hidden by the actor is excluded from *both* sides.
    The alpha signal is exterior contrast, not a physical opacity estimate.
    """
    _, basis = _frame(anchors)
    resolution = 1 / np.linalg.norm(basis[0])
    _check(set(samples) == set(TAGS) and all(a.shape == (len(rows), len(x), 3) and np.isfinite(a).all()
           for a in samples.values()) and np.all(np.diff(x) > 0), "Incomplete matched series")
    edges = np.asarray(photo, float)
    _check(edges.shape == (len(rows),101) and np.isfinite(edges).all() and
           (np.diff(edges, axis=1) >= 0).all(), "Invalid ordered photo matte")
    hidden, repeat = (samples[tag] for tag in ("hidden", "bare"))
    def exterior(a):
        return a[..., 1] > 1.30 * np.maximum(a[..., 0], a[..., 2])
    outside = exterior(hidden) & exterior(repeat) & (np.linalg.norm(hidden-repeat, axis=2) < 6.)
    out = []
    for i, r in enumerate(rows):
        visible = outside[i]
        # Include only reference samples in the same exterior interval as the
        # measurement. A disconnected green gap behind a curl is not a new root.
        reference = edges[i]
        ix = np.searchsorted(x, reference)
        present = (ix < len(x)) & (reference >= x[0]) & visible[ix.clip(max=len(x)-1)]
        station = dict(level=r["level"], observations=int(present.sum()))
        out.append(station)
        if present.sum() < 12:
            station["status"] = "occluded"
            continue
        target = np.percentile(reference[present], [8,50,92]).tolist()
        seen = {}
        for tag, a in samples.items():
            if tag in ("hidden","bare"):
                continue
            bare = repeat if tag in ("repeat","again") else hidden
            seen[tag] = _visible(np.linalg.norm(a[i]-bare[i],axis=1),x,visible)
        station["measurements"] = seen
        if not all(seen.values()):
            station["status"] = "unobserved"
            continue
        tests = {key:_judge(seen,target[j],"x",j,resolution) for j,key in
                 enumerate(("inner","centre","outer"))}
        tests["width"] = _judge(seen,target[2]-target[0],"spread",None,resolution)
        station.update(status="measured", tests=tests)
    return out


def correction(rows, measured, *, gain=.65, bound=.024):
    """One bounded calibration using actual material response per exterior station.

    Do not chase an unobserved, uncertain or missing lower tip. No averaging
    across rows, sides, exposures, hair styles or people.
    """
    _check(len(rows) == len(measured) and 0 < gain <= 1 and 0 < bound <= .05, "Calibration limits")
    result = []
    for row, obs in zip(rows, measured):
        _check(row["level"] == obs["level"], "Mismatched stations")
        target = np.array(row["reference"], dtype=float)
        if obs["status"] == "measured":
            for j, key in enumerate(("inner", "centre", "outer")):
                test = obs["tests"][key]
                delta = np.asarray(test["target"]) - np.asarray(test["after"])
                if np.min(delta) * np.max(delta) > 0 and min(abs(delta)) > test["floor"]:
                    target[j] += np.clip(delta[np.argmin(abs(delta))]*gain, -bound, bound)
        if np.min(np.diff(target)) <= .002:
            target = np.asarray(row["reference"], dtype=float)
        result.append(dict(level=row["level"], reference=target.tolist()))
    return result
