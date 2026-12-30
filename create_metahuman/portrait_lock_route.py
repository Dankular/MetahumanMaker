"""Use a per-point RGB gain field once on an attribute-based strand material.

The source groom must have no pigment on this channel. Only the trial groom
stores a gain there. The caller supplies an isolated material with its own
final BaseColor multiplier, and remains responsible for trial and rollback.
"""

import math


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _key(name):
    return str(name).replace(" ", "").lower()


def _routes(lib, material):
    """Find every direct consumer of the imported strand color on the root graph."""
    for node in lib.get_material_expressions(material):
        names = lib.get_material_expression_input_names(node)
        sources = lib.get_inputs_for_material_expression(material, node)
        outputs = lib.get_input_node_output_names_for_material_expression(node)
        for i, (name, source, pin) in enumerate(
            zip(names, sources, outputs, strict=True)
        ):
            if (
                source
                and source.get_class().get_name() == "MaterialExpressionHairAttributes"
            ):
                if _key(pin) == "basecolor":
                    yield node, i, str(name), source


def isolate(material, *, gain_name, source_has_pigment, api=None):
    """Replace only the original pigment input on a disposable material.

    Reject unrecognized consumers and unguarded multipliers. Keep the existing
    attribute terminal, static permutations and the gain multiplier intact.
    No original material, asset or actor is modified.
    """
    if api is None:
        import unreal as api

    lib = api.MaterialEditingLibrary
    package = api.find_object(None, "/Engine/Transient")

    def private(obj):
        return package and obj and obj.get_outermost() == package

    _require(
        private(material) and source_has_pigment is False,
        "Need a transient gain-only material",
    )
    prop = api.MaterialProperty.MP_MATERIAL_ATTRIBUTES
    terminal = lib.get_material_property_input_node(material, prop)
    _require(
        private(terminal)
        and terminal.get_class().get_name()
        == "MaterialExpressionSetMaterialAttributes",
        "Expected an attribute override",
    )
    routes = list(_routes(lib, material))
    _require(len(routes) == 2, "Unrecognized strand color routing")
    pigment = next((r for r in routes if _key(r[2]) == "basecolorhairattribute"), None)
    gain = next(
        (
            r
            for r in routes
            if r[0].get_class().get_name() == "MaterialExpressionMultiply"
        ),
        None,
    )
    _require(
        pigment
        and gain
        and pigment[0].get_class().get_name()
        == "MaterialExpressionMaterialFunctionCall"
        and all(private(q[0]) and private(q[3]) for q in routes),
        "Expected separate strand pigment and gain inputs",
    )
    node, i, pin, _ = pigment
    args = lib.get_inputs_for_material_expression(material, gain[0])
    knob = args[1 - gain[1]] if len(args) == 2 else None
    _require(
        private(knob)
        and knob.get_class().get_name() == "MaterialExpressionScalarParameter"
        and str(knob.get_editor_property("parameter_name")) == gain_name,
        "Unrelated color multiplier",
    )
    original = list(lib.get_inputs_for_material_expression(material, node))
    black = lib.create_material_expression(
        material, api.MaterialExpressionConstant3Vector, -720, 680
    )
    _require(private(black), "Unexpected expression owner")
    black.set_editor_property("constant", api.LinearColor(0.0, 0.0, 0.0, 1.0))
    _require(
        lib.connect_material_expressions(black, "", node, pin), "Missing pigment pin"
    )
    original[i] = black
    errors = lib.recompile_material(material)
    _require(not errors, "Material compilation " + str(errors))
    _require(
        list(lib.get_inputs_for_material_expression(material, node)) == original
        and list(_routes(lib, material)) == [gain]
        and lib.get_material_property_input_node(material, prop) == terminal,
        "Changed unrelated color inputs",
    )
    return dict(
        pigment_input=pin, replacement_rgb=[0.0] * 3, multiplier=gain_name, consumers=1
    )


def neutral(values):
    """A zero multiplier must reproduce the original color before testing tint.

    The value of each channel must stay inside the original control pair's
    noise allowance relative to *both* controls. A noisy test cannot grant
    itself more tolerance. Inputs are in 8-bit display codes.
    """
    keys = ("control", "repeat", "zero", "zero_reset", "restored")
    if any(values.get(k) is None for k in keys):
        return dict(observed=False, passed=False)
    rows = [values[k] for k in keys]
    _require(
        all(
            len(row) == 3 and all(math.isfinite(x) and 0 <= x <= 255 for x in row)
            for row in rows
        ),
        "Invalid RGB strip",
    )
    noise = [max(1.0, abs(a - b)) for a, b in zip(*rows[:2], strict=True)]
    changes = {
        k: [
            max(abs(v - a), abs(v - b))
            for a, b, v in zip(*rows[:2], values[k], strict=True)
        ]
        for k in keys[2:]
    }
    return dict(
        observed=True,
        repeat_noise=noise,
        drift=changes,
        passed=all(
            gap <= limit
            for sample in changes.values()
            for gap, limit in zip(sample, noise, strict=True)
        ),
    )


def check(views):
    """Require each fixed optical window plus an independently detected strip."""
    windows = {"control", "repeat", "zero", "zero_reset", "per_frame"}
    _require(
        views
        and any(
            set(v["scope"]) == {"upper", "middle", "lower"} for v in views.values()
        ),
        "Need a complete lock view",
    )
    outcomes = {}
    for role, view in views.items():
        scope, strips = set(view["scope"]), view["strips"]
        _require(
            scope in ({"upper"}, {"upper", "middle", "lower"}),
            "Unexpected strand regions",
        )
        observed = {
            window: {
                name: neutral(strips.get(window, {}).get(name, {}).get("values", {}))
                for name in sorted(scope)
            }
            for window in sorted(windows)
        }
        zero = all(v["passed"] for w in observed.values() for v in w.values())
        fitted = all(
            strips.get(w, {}).get(name, {}).get("passed") is True
            for w in windows
            for name in scope
        )
        outcomes[role] = dict(
            neutral=zero,
            strips=observed,
            passed=zero
            and fitted
            and view["root_gain"] == 0
            and view["upper_gain"] == 0,
        )
    return dict(
        views=outcomes,
        review=all(q["passed"] for q in outcomes.values()),
        selected=False,
    )
