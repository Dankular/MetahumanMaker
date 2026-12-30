"""Transient graph, channel drift, source-pigment and hold tests."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "create_metahuman"))
import portrait_lock_route as route
import portrait_strand_material as strand


class Node:
    def __init__(self, kind, *slots):
        self.kind = kind
        self.package = "transient"
        self.slots = {name: (node, pin) for name, node, pin in slots}

    def get_class(self):
        return SimpleNamespace(get_name=lambda: "MaterialExpression" + self.kind)

    def get_outermost(self):
        return self.package

    def set_editor_property(self, key, value):
        setattr(self, key, value)

    def get_editor_property(self, key):
        return getattr(self, key)


def graph():
    attr = Node("HairAttributes")
    knob = Node("ScalarParameter")
    knob.parameter_name = "gain"
    pigment = Node(
        "MaterialFunctionCall",
        ("BaseColorHairAttribute", attr, "BaseColor"),
        ("Other", knob, ""),
    )
    gain = Node("Multiply", ("A", attr, "BaseColor"), ("B", knob, ""))
    end = Node("SetMaterialAttributes")

    def connect(new, pin, dst, name):
        dst.slots[name] = (new, pin)
        return True

    lib = SimpleNamespace(
        get_material_expressions=lambda m: [gain, pigment],
        get_material_property_input_node=lambda m, p: end,
        get_material_expression_input_names=lambda node: list(node.slots),
        get_inputs_for_material_expression=lambda m, node: [
            q[0] for q in node.slots.values()
        ],
        get_input_node_output_names_for_material_expression=lambda node: [
            q[1] for q in node.slots.values()
        ],
        create_material_expression=lambda m, k, x, y: Node(k),
        connect_material_expressions=connect,
        recompile_material=lambda m: [],
    )
    api = SimpleNamespace(
        MaterialEditingLibrary=lib,
        MaterialProperty=SimpleNamespace(MP_MATERIAL_ATTRIBUTES="attrs"),
        MaterialExpressionConstant3Vector="Constant3Vector",
        LinearColor=lambda *v: v,
        find_object=lambda a, b: "transient",
    )
    return Node("Material"), api, pigment, gain


class TestLock(unittest.TestCase):
    def test_constructor(self):
        from copy import deepcopy

        class Instance(Node):
            def __init__(self, parent):
                super().__init__("Instance")
                self.parent = parent
                self.values = {}

            def get_base_material(self):
                return self.parent

            def copy_material_instance_parameters(self, source):
                self.values = source.values.copy()

            def set_scalar_parameter_value(self, k, v):
                self.values[k] = v

            def get_scalar_parameter_value(self, k):
                return self.values[k]

        original, api, p, g = graph()
        original.use_material_attributes = True
        original.get_name = lambda: "material"
        original.terminal = Node("FeatureLevelSwitch")
        original.nodes = [p]
        original.package = "original"
        source = Instance(original)
        source.values["roughness"] = 0.7

        def clone(obj, pkg):
            copy = deepcopy(obj)
            copy.package = pkg
            return copy

        def create(root, kind, x, y):
            n = Node(kind)
            root.nodes.append(n)
            return n

        holder = {}

        def connect(node, pin, prop):
            holder["active"] = node
            return True

        for k in (
            "BreakMaterialAttributes",
            "HairAttributes",
            "ScalarParameter",
            "Multiply",
            "Add",
            "SetMaterialAttributes",
        ):
            setattr(api, "MaterialExpression" + k, k)
        api.SystemLibrary = SimpleNamespace(duplicate_object=clone)
        api.MaterialInstanceDynamic = Instance
        api.MaterialInstanceConstant = type("Parent", (), {})
        api.MaterialLibrary = SimpleNamespace(
            create_dynamic_material_instance=lambda world, m: Instance(m)
        )
        api.Guid = lambda: SimpleNamespace(import_text=lambda s: None)
        lib = api.MaterialEditingLibrary
        lib.get_material_expressions = lambda root: root.nodes
        lib.get_scalar_parameter_names = lambda _: ["roughness"]
        lib.create_material_expression = create
        lib.get_material_property_input_node = lambda root, prop: holder.get(
            "active", root.terminal
        )
        lib.get_material_property_input_node_output_name = lambda root, prop: ""
        lib.connect_material_property = connect
        lib.get_material_expression_input_names = lambda node: (
            ["MaterialAttributes", "Base Color"]
            if node.kind == "SetMaterialAttributes"
            else list(node.slots)
        )
        with self.assertRaises(ValueError):
            strand.create("world", source, 0.5, source_has_pigment=True, api=api)
        mid, receipt = strand.create(
            "world", source, 0.5, source_has_pigment=False, api=api
        )
        self.assertEqual(source.values, {"roughness": 0.7})
        self.assertEqual(mid.values, {strand.GAIN: 0.5, "roughness": 0.7})
        self.assertIsNot(mid.parent, original)
        self.assertEqual(receipt["isolation"]["consumers"], 1)
        self.assertEqual(p.slots["BaseColorHairAttribute"], g.slots["A"])

    def test_isolate(self):
        m, api, p, g = graph()
        original = g.slots.copy()
        result = route.isolate(m, api=api, source_has_pigment=False, gain_name="gain")
        self.assertEqual(result["consumers"], 1)
        self.assertEqual(p.slots["BaseColorHairAttribute"][0].constant, (0, 0, 0, 1))
        self.assertEqual(g.slots, original)
        self.assertEqual(p.slots["Other"], g.slots["B"])
        with self.assertRaises(ValueError):
            route.isolate(m, api=api, source_has_pigment=False, gain_name="gain")

    def test_guards(self):
        m, api, p, g = graph()
        for pigment, knob in ((True, "gain"), (None, "gain"), (False, "other")):
            with self.assertRaises(ValueError):
                route.isolate(m, api=api, source_has_pigment=pigment, gain_name=knob)
        m.package = "source"
        with self.assertRaises(ValueError):
            route.isolate(m, api=api, source_has_pigment=False, gain_name="gain")
        self.assertEqual(p.slots["BaseColorHairAttribute"], g.slots["A"])

    def test_neutral(self):
        colors = {
            k: [160.0, 170.0, 220.0]
            for k in ("control", "repeat", "zero", "zero_reset", "restored")
        }
        view = dict(
            scope=["upper", "middle", "lower"],
            root_gain=0,
            upper_gain=0,
            strips={
                k: {
                    s: dict(values=dict(colors), passed=True)
                    for s in ("upper", "middle", "lower")
                }
                for k in ("control", "repeat", "zero", "zero_reset", "per_frame")
            },
        )
        self.assertTrue(route.check({"wide": view})["review"])
        view["strips"]["repeat"]["middle"]["values"]["zero_reset"] = [160, 172, 220]
        self.assertFalse(route.check({"wide": view})["review"])
        del view["strips"]["repeat"]["middle"]
        self.assertFalse(route.check({"wide": view})["review"])


if __name__ == "__main__":
    unittest.main()
