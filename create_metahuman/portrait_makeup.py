"""Layer per-person makeup on a verified neutral UV texture in the editor.

The host provides its active map stack and redraw callback. Inputs are
already verified textures paired with their source digests. Nothing is saved.
"""
import math

GROUP = {
    "lipUpper": "lips",
    "lipLower": "lips",
    "linerL": "liner",
    "linerR": "liner",
    "wingL": "wings",
    "wingR": "wings",
    "browL": "brows",
    "browR": "brows",
}
TAG = "_character_makeup"
EYE_VARIANTS = {"lowerL", "lowerR", "sweepL", "sweepR"}


def weights(plan, settings, zones):
    variants = plan.get("schema") == "native-makeup-v4"
    allowed = set(GROUP) | EYE_VARIANTS if variants else set(GROUP)
    if not isinstance(zones, dict) or not set(zones) <= allowed:
        raise ValueError("Unknown makeup region")
    for value in [*settings.values(), *zones.values()]:
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Makeup weights must be in [0,1]")
    weights = {}
    for name, row in plan["regions"].items():
        if "skip" in row or (variants and name in EYE_VARIANTS):
            continue
        gain = float(settings[GROUP[name]] * zones.get(name, 1.0))
        if gain > 0.0005:
            weights[name] = gain
    if variants:
        for side in "LR":
            lower, wing, sweep = (name + side for name in ("lower", "wing", "sweep"))
            amount = settings["liner"] * zones.get(lower, 0.0)
            if amount > 0.0005 and "skip" not in plan["regions"][lower]:
                weights[lower] = amount
            mix = zones.get(sweep, 0.0)
            if mix and wing in weights and "skip" not in plan["regions"][sweep]:
                total = weights[wing]
                weights[sweep] = total * mix
                weights[wing] = total * (1.0 - mix)
                if not weights[wing]:
                    del weights[wing]
    return weights


def install(live, rows, weights, redraw, skin):
    """Add our own correction slots only. A failed redraw restores the prior stack."""
    old = live.get(TAG, {})
    base = live.get("corrections", {})
    maps = live["maps"]
    slots = {f"makeup_{name}_{rows[name][0]}": name for name in weights}
    kept = {key: v for key, v in base.items() if key not in old}
    if set(slots) & (set(maps) - set(old)):
        raise ValueError("Makeup slot collision")
    saved = {k: maps[k] for k in old if k in maps}
    try:
        for key in old:
            maps.pop(key, None)
        for key, name in slots.items():
            maps[key] = rows[name][1]
        live["corrections"] = {**kept, **{key: weights[name] for key, name in slots.items()}}
        live[TAG] = slots
        redraw()
        if slots:
            target = live["targets"].get(("", "Basecolor"))
            if not target or skin().get_texture_parameter_value("Basecolor") != target:
                raise RuntimeError("Makeup did not reach the live head material")
    except Exception:
        for key in slots:
            maps.pop(key, None)
        maps.update(saved)
        live["corrections"] = base
        live[TAG] = old
        redraw()
        raise
    return weights


def readback(live, skin):
    """Check that every requested layer survived the last pose or density update."""
    slots = live.get(TAG, {})
    if not slots:
        return {}
    key = ('', 'Basecolor')
    active = dict(live['previous'].get(key, ()))
    if skin().get_texture_parameter_value('Basecolor') != live['targets'][key]:
        raise RuntimeError('The head is using a different base color')
    if any(k not in active or k not in live['maps']
           or not math.isclose(active[k], live['corrections'][k], abs_tol=.00005)
           for k in slots):
        raise RuntimeError('Makeup was lost during the skin update')
    return {name:active[k] for k,name in slots.items()}
