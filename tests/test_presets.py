"""The h3, ph3 and h3i UI presets in Forge Neo's preset registry (register_arch, from on_ui_settings), and the hook
that stays out of the way of the older per-architecture tables (test_ph3.PresetTests covers those)."""

import enum
import importlib
import sys
import unittest
from unittest.mock import patch

import forge_stubs

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def registry(builtin=("sd", "wan")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        if arch in PresetArch.choices():
            raise ValueError(f'Architecture "{arch}" is already registered...')
        registered[arch] = preset

    return forge_stubs.module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


class PresetCase(unittest.TestCase):
    def load(self, stubs):
        """forge_h3.native.presets imported against the stand-ins, and dropped again after the test."""
        # start/addCleanup rather than enterContext, so the test also runs on Python 3.10
        patcher = patch.dict(sys.modules, {"modules": forge_stubs.module("modules"),
                                           "modules_forge": forge_stubs.module("modules_forge"), **stubs})
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("forge_h3.native.presets", None)
        self.addCleanup(sys.modules.pop, "forge_h3.native.presets", None)
        return importlib.import_module("forge_h3.native.presets")


class RegistryTests(PresetCase):
    def setUp(self):
        self.added = []
        self.callbacks = forge_stubs.module("modules.script_callbacks", on_ui_settings=self.added.append)

    def test_all_three_at_ui_settings(self):
        presets_module, registered = registry()
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        self.assertTrue(presets.uses_registry())
        presets.register()  # the tables' path does nothing here
        self.assertEqual(registered, {})
        presets.hook()
        self.assertEqual(len(self.added), 1)  # one callback for the three
        self.added[0]()
        self.added[0]()  # a second UI build in the same run: already there, no error
        self.assertEqual(list(registered), ["h3", "ph3", "h3i"])
        self.assertEqual([registered[a]["name"] for a in registered], ["MiniMax H3", "P-H3-Image", "MiniMax-H3-Image"])
        for arch, preset in registered.items():
            self.assertEqual(preset["arch"], arch)
            self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
            for part in ("t2i", "hr", "i2i"):
                self.assertLessEqual(set(preset[part]), SAMPLING)
                self.assertEqual((preset[part]["width"], preset[part]["height"]),
                                 (0, 0) if arch == "h3" or part == "hr" else (2048, 2048))

        h3, ph3, h3i = registered["h3"], registered["ph3"], registered["h3i"]
        self.assertEqual((h3["t2i"]["sampler"], h3["t2i"]["scheduler"], h3["t2i"]["step"], h3["t2i"]["cfg"]),
                         ("Res Multistep", "Simple", 20, 1.0))
        # the video flow shift, with its slider
        self.assertTrue(h3["shift"])
        self.assertEqual({h3[part]["shift"] for part in ("t2i", "hr", "i2i")}, {12.0})
        self.assertEqual((ph3["t2i"]["sampler"], ph3["t2i"]["step"], ph3["t2i"]["cfg"]), ("Euler", 8, 1.0))
        self.assertEqual((h3i["i2i"]["sampler"], h3i["i2i"]["scheduler"], h3i["i2i"]["step"]),
                         ("H3-Image LCM", "Simple", 6))
        # the stills sample on their own grids: no Shift slider and no shift values
        for preset in (ph3, h3i):
            self.assertNotIn("shift", preset)
            self.assertFalse([part for part in ("t2i", "hr", "i2i") if "shift" in preset[part]])

    def test_a_preset_forge_has_leaves_the_others(self):
        presets_module, registered = registry(builtin=("sd", "h3i"))
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        presets.hook()
        self.added[0]()
        self.assertEqual(list(registered), ["h3", "ph3"])

    def test_a_refused_preset_leaves_the_others(self):
        presets_module, registered = registry()
        refuse = presets_module.register_arch

        def register_arch(arch, preset):
            if arch == "ph3":
                raise RuntimeError("refused")
            refuse(arch, preset)

        presets_module.register_arch = register_arch
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        presets.hook()
        self.added[0]()
        self.assertEqual(list(registered), ["h3", "h3i"])


class TablesTests(PresetCase):
    def test_no_hook_without_the_registry(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "wan": 2})
        presets = self.load({"modules_forge.presets": forge_stubs.module(
            "modules_forge.presets", PresetArch=PresetArch, register=lambda templates: None)})
        self.assertFalse(presets.uses_registry())
        presets.hook()  # no modules.script_callbacks here: hook() must not reach for it


if __name__ == "__main__":
    unittest.main()
