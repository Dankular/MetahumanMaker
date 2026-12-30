"""Validation of signed UV relief changes, with independent held-out measurements.

A measured field is a tangent-space slope change (X right, Y down), already
registered to this UV atlas. Never feed an RGB beauty frame as a slope field.
"""
import numpy as np

if __package__:
    from . import portrait_skin as skin
else:
    import portrait_skin as skin


def _slope(height):
    y, x = np.gradient(height)
    return np.stack((x, y), -1)


def _signed(a, b):
    scale = np.linalg.norm(a.ravel())*np.linalg.norm(b.ravel())
    return float((a*b).sum(dtype=np.float64)/scale) if scale > 1e-12 else None


def registration(predicted, record, use):
    """Compare measured signed detail against duplicate noise and a one-texel slide."""
    keys = ('change', 'repeat', 'release')
    if not all(k in record for k in keys):
        return dict(status='missing_repeat_or_release')
    delta, repeat, release = [np.asarray(record[k], dtype=np.float32) for k in keys]
    if any(v.shape != predicted.shape or not np.isfinite(v).all() for v in (delta,repeat,release)):
        raise ValueError('Measured slopes must be finite UV-aligned pairs')
    valid = np.array(use, bool)
    if 'valid' in record:
        observed = np.asarray(record['valid'])
        if observed.shape != valid.shape or observed.dtype != np.bool_:
            raise ValueError('Expected boolean held-out coverage')
        valid &= observed
    y, x = np.nonzero(valid)
    inner = (y > 0) & (x > 0) & (y+1 < len(use)) & (x+1 < use.shape[1])
    y, x = y[inner], x[inner]
    if len(y) < 32:
        return dict(status='insufficient', samples=len(y))
    actual = delta[y, x]
    corr = _signed(predicted[y, x], actual)
    if corr is None:
        return dict(status='unresolved', samples=len(y))
    shifts = [_signed(predicted[y+dy, x+dx], actual)
              for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    if any(v is None for v in shifts):
        return dict(status='insufficient_motion_support', samples=len(y))
    def rms(v):
        return float(np.sqrt(np.mean(v*v, dtype=np.float64)))
    noise = rms(actual-repeat[y, x])
    signal = rms(actual)
    residual = rms(release[y, x])
    enough = signal > max(1e-7, 3*noise)
    stable = residual <= max(1e-7, 2*noise)
    passed = enough and stable and corr > max(.50, max(shifts))
    return dict(status='registered' if passed else 'hold', samples=len(y), signed_agreement=corr,
                strongest_shift=max(shifts), signal=signal, noise=noise, return_rms=residual)


def assess(pores, relief, roots, tensor, interior, masks, measurements=None):
    """Evaluate both principal axes, retaining pure shear even when area change is zero."""
    bands = {'combined': (pores, relief-pores)}
    if roots is not None:
        if roots.shape != pores.shape or not np.isfinite(roots).all():
            raise ValueError('Expected the root height from this bake')
        root_delta = skin.directional(roots, tensor, interior)
        # Preserve the exact clamped total. The pore term includes cross-band saturation.
        bands.update(roots=(roots, root_delta), pores=(pores-roots, relief-pores-root_delta))
    xx, yy, xy = np.moveaxis(tensor, -1, 0)
    gap = np.hypot(xx-yy, 2*xy)
    theta = .5*np.arctan2(2*xy, xx-yy)
    cs, sn = np.cos(theta), np.sin(theta)
    windows = (('stretch', .5*(xx+yy+gap) > .055, cs, sn),
               ('compression', .5*(xx+yy-gap) < -.055, -sn, cs))
    maps, report = {}, {}
    for band, (rest, delta) in bands.items():
        before, prediction = _slope(rest), _slope(delta)
        maps['strain_'+band] = prediction
        rows = report[band] = {}
        for direction, active, dx, dy in windows:
            start = before[..., 0]*dx+before[..., 1]*dy
            change = prediction[..., 0]*dx+prediction[..., 1]*dy
            for region, mask in masks.items():
                eligible = (mask > .25) & active
                if not eligible.any():
                    continue
                count = int(eligible.sum())
                row = rows.setdefault(region, {})[direction] = dict(texels=count, status='insufficient')
                if count < 32:
                    continue
                base = start[eligible]
                norm = np.linalg.norm(base)
                if norm < 1e-8:
                    continue
                ratio = float(np.linalg.norm(base+change[eligible])/norm)
                correct = ratio < 1. if direction == 'stretch' else ratio > 1.
                row.update(status='expected' if correct else 'reversed', slope_ratio=ratio)
                # Independent held-out angles remain individual even on opposite sides.
                row['measured'] = {name:registration(prediction, seen[band], eligible)
                                   for name,seen in (measurements or {}).items() if band in seen}
    return maps, report
