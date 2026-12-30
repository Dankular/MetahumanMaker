"""Build the native strand-tint material on a temporary copy in Unreal.
No asset writes, component changes or actor operations are performed.
"""

if __package__:
    from . import portrait_lock_route as route
else:
    import portrait_lock_route as route


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


# FMaterialAttributeDefinitionMap, MP_BaseColor. All other attributes pass through.
BASE = "69B8D33616ED4D499AA497292F050F7A"
GAIN = "FittedLowerLockGain"


def create(world, source, amount, *, source_has_pigment, api=None):
    """Create an isolated gain-only strand MID. Caller owns the validated source and rollback."""
    if api is None:
        import unreal as api
    u = api
    _check(world and source_has_pigment is False, "Expected pigment-free source groom")

    lib = u.MaterialEditingLibrary
    package = u.find_object(None, "/Engine/Transient")
    prop = u.MaterialProperty.MP_MATERIAL_ATTRIBUTES
    _check(
        package and isinstance(source, u.MaterialInstanceDynamic) and 0 <= amount <= 1,
        "Expected live hair",
    )

    def clone(obj):
        alt = u.SystemLibrary.duplicate_object(obj, package)
        _check(
            alt and alt != obj and alt.get_outermost() == package,
            "Non-transient material",
        )
        return alt

    orig = source.get_base_material()
    _check(
        orig.get_editor_property("use_material_attributes"), "Require attribute graph"
    )
    root = clone(orig)
    node = lib.get_material_property_input_node(root, prop)
    pin = lib.get_material_property_input_node_output_name(root, prop)
    _check(
        node and node.get_outermost() == package, "Missing transient attribute terminal"
    )
    _check(
        GAIN not in map(str, lib.get_scalar_parameter_names(root)), "Already patched"
    )

    def expression(kind, x, y):
        result = lib.create_material_expression(
            root, getattr(u, "MaterialExpression" + kind), x, y
        )
        _check(
            result and result.get_outermost() == package, "Unexpected expression owner"
        )
        return result

    split = expression("BreakMaterialAttributes", -860, 100)
    attr = expression("HairAttributes", -860, 500)
    knob = expression("ScalarParameter", -860, 900)
    knob.set_editor_property("parameter_name", GAIN)
    mult = expression("Multiply", -650, 400)
    plus = expression("Add", -450, 400)
    plus.set_editor_property("const_b", 1.0)
    tint = expression("Multiply", -250, 200)
    join = expression("SetMaterialAttributes", -50, 0)
    key = u.Guid()
    key.import_text(BASE)
    join.set_editor_property("attribute_set_types", [key])
    slots = list(map(str, lib.get_material_expression_input_names(join)))
    _check(len(slots) == 2, "Unexpected attribute slots " + str(slots))
    for src, out, dst, slot in (
        (node, pin, split, ""),
        (attr, "BaseColor", mult, "A"),
        (knob, "", mult, "B"),
        (mult, "", plus, "A"),
        (split, "BaseColor", tint, "A"),
        (plus, "", tint, "B"),
        (node, pin, join, slots[0]),
        (tint, "", join, slots[1]),
    ):
        _check(
            lib.connect_material_expressions(src, out, dst, slot),
            "Unbound " + str(out) + "/" + slot,
        )
    _check(
        lib.connect_material_property(join, "", prop)
        and lib.get_material_property_input_node(root, prop) == join
        and list(lib.get_inputs_for_material_expression(root, join)) == [node, tint],
        "Attribute result disconnected",
    )
    details = route.isolate(
        root, gain_name=GAIN, source_has_pigment=source_has_pigment, api=u
    )
    parents = []
    parent = source.get_editor_property("parent")
    while isinstance(parent, u.MaterialInstanceConstant):
        parents.append(parent)
        parent = parent.get_editor_property("parent")
    _check(parent == orig, "Unsupported instance hierarchy")
    material = root
    for parent in reversed(parents):
        child = clone(parent)
        lib.set_material_instance_parent(child, material)
        lib.update_material_instance(child)
        material = child
    mid = u.MaterialLibrary.create_dynamic_material_instance(world, material)
    _check(mid and mid.get_base_material() == root, "Detached dynamic instance")
    mid.copy_material_instance_parameters(source)
    mid.set_scalar_parameter_value(GAIN, amount)
    gain = mid.get_scalar_parameter_value(GAIN)
    _check(abs(gain - amount) < 1e-5, "Tint control not bound")
    return mid, dict(
        material=orig.get_name(),
        terminal=node.get_class().get_name(),
        slots=slots,
        attribute=BASE,
        amount=gain,
        instances=len(parents),
        isolation=details,
    )
