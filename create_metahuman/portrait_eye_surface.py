"""Vessel contrast from native sclera colour, plus per-eye transient controls.

The numerical builder runs on the host. The state transition needs only the
standard library and reuses the fitted eye's existing linear render targets.
"""
import re


def fine_vessels(source):
    """Reinforce narrow red ridges on a linear 1024² RGBA sclera atlas."""
    import numpy as np
    from scipy.ndimage import gaussian_filter

    color = np.asarray(source, dtype=np.float32)
    if color.shape != (1024, 1024, 4) or not np.isfinite(color).all() or color.min() < 0:
        raise ValueError('Expected finite, nonnegative linear 1024² RGBA sclera samples')
    red = color[..., 0] - .5 * (color[..., 1] + color[..., 2])
    ridge = gaussian_filter(red, .8) - gaussian_filter(red, 5.)
    lo, hi = np.maximum([.002, .007], np.quantile(ridge, [.95, .997]))
    if hi <= lo:
        raise ValueError('No calibrated native vessel contrast')
    # A red limbus alone is insufficient. Require a local positive ridge.
    t = np.clip((ridge - lo) / (hi - lo), 0., 1.)
    u = np.clip((red - .012) / (.055 - .012), 0., 1.)
    line = (t*t*(3.-2.*t)) * (u*u*(3.-2.*u))
    if not (line > 0).any():
        raise ValueError('No vessel ridges on this source')
    fine = color.copy()
    fine[..., 1:3] *= (1. - .08 * line)[..., None]
    return fine


def transition(fields, eyes, enabled, *, version, manifest, proof, load, draw, readback):
    """Apply a verified pair to existing independent dynamic eye materials.

    load(side, fine) returns a preverified linear texture, draw(target, texture,
    layers) is the same callback used for field mounting and readback(side,
    target, fine) must verify the target's actual pixel content. All sources
    for application and rollback are obtained before changing either eye.
    A disabled pair removes the override marker. A failed operation restores
    the previous state and raises, including on an unverifiable rollback.
    """
    sides = ('L', 'R')
    if (set(enabled) != set(sides) or any(type(v) is not bool for v in enabled.values())
            or set(eyes) != set(sides) or eyes['L'] == eyes['R']):
        raise ValueError('Require independent eye materials and two boolean controls')
    if (fields['version'] != version or fields['source'] != manifest or
            not all(isinstance(s, str) and re.fullmatch('[a-f0-9]{64}', s)
                    for s in (version, manifest, proof))):
        raise ValueError('Different fitted eye version or evidence')
    marker = fields.get('vessel_control')
    before = dict(L=False, R=False)
    if marker is not None:
        old = marker['enabled']
        if (marker['proof'] != proof or set(old) != set(sides)
                or not all(type(v) is bool for v in old.values())):
            raise ValueError('Unverified previous vessel controls')
        before.update(old)
    slot = 'Sclera Basecolor'
    targets = {}
    for s in sides:
        match = [t for m, k, _, t in fields['handles'] if m == eyes[s] and k == slot]
        if (len(match) != 1 or match[0] is None or 'vessel.' + s not in fields['installed']
                or eyes[s].get_texture_parameter_value(slot) != match[0]):
            raise ValueError('Missing fitted sclera target ' + s)
        targets[s] = match[0]
    if targets['L'] == targets['R']:
        raise ValueError('Shared sclera targets')

    def verify(expected):
        for side in sides:
            target = targets[side]
            if (eyes[side].get_texture_parameter_value(slot) != target
                    or readback(side, target, expected[side]) is not True):
                raise RuntimeError('Sclera content mismatch ' + side)

    verify(before)
    changed = [s for s in sides if enabled[s] != before[s]]
    if not changed:
        return dict(before)
    textures = {(s, fine): load(s, fine) for s in changed for fine in (False, True)}
    if any(v is None for v in textures.values()):
        raise RuntimeError('Missing sclera texture')
    touched = []
    try:
        for s in changed:
            touched.append(s)
            draw(targets[s], textures[s, enabled[s]], [])
        verify(enabled)
    except Exception:
        for s in reversed(touched):
            draw(targets[s], textures[s, before[s]], [])
        verify(before)
        raise
    if any(enabled.values()):
        fields['vessel_control'] = dict(proof=proof, enabled=dict(enabled))
    else:
        fields.pop('vessel_control', None)
    return dict(enabled)
