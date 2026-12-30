"""The h3, ph3 and h3i UI presets in Forge Neo's preset registry (register_arch, from on_ui_settings), and the hook
that stays out of the way of the older per-architecture tables (test_ph3.PresetTests covers those); then the helpers
that read the selected preset (preset_arch, preset_name, preset_values, preset_fps) in both systems."""

import enum
import importlib
import sys
import types
import unittest
from dataclasses import dataclass
from typing import Optional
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


@dataclass
class Sampling:
    """modules_forge.presets.Sampling of the registry."""
    sampler: str
    scheduler: str
    step: int
    cfg: float
    width: int
    height: int
    batch_size: Optional[int] = 1
    dcfg: Optional[float] = 1.0
    shift: Optional[float] = 1.0


@dataclass
class Preset:
    """modules_forge.presets.Preset of the registry: what main_entry.ALL_PRESETS and DEFAULTS hold."""
    name: str
    arch: str
    t2i: Sampling
    hr: Sampling
    i2i: Sampling
    distill: Optional[bool] = False
    shift: Optional[bool] = False
    fps: Optional[int] = 0

    def __post_init__(self):
        for field in ("t2i", "hr", "i2i"):
            if isinstance(value := getattr(self, field), dict):
                setattr(self, field, Sampling(**value))


def sampling(sampler, steps, cfg=1.0, shift=1.0, scheduler="Simple"):
    return {"sampler": sampler, "scheduler": scheduler, "step": steps, "cfg": cfg, "width": 0, "height": 0,
            "shift": shift}


class RegistryHelperTests(PresetCase):
    """With the registry the selected preset is a name; its arch, values and frame rate are fields of the preset."""

    def setUp(self):
        presets_module, _ = registry()
        self.opts = types.SimpleNamespace(forge_preset="MiniMax H3 Turbo")
        self.main_entry = forge_stubs.module("modules_forge.main_entry")
        self.presets = self.load({"modules_forge.presets": presets_module,
                                  "modules_forge.main_entry": self.main_entry,
                                  "modules.shared": forge_stubs.module("modules.shared", opts=self.opts)})
        # the extension's presets as Forge loads them from register_arch, plus a user's own and two of Forge's
        h3, ph3, h3i = (Preset(**self.presets.preset(arch)) for arch in ("h3", "ph3", "h3i"))
        turbo = Preset("MiniMax H3 Turbo", "h3", t2i=sampling("Res Multistep", 8, shift=6.0),
                       hr=sampling("Use same sampler", 8, shift=6.0), i2i=sampling("Euler", 12, cfg=0.0, shift=6.0),
                       shift=True)
        wan = Preset("Wan 2.2", "wan", t2i=sampling("Euler", 8), hr=sampling("Euler", 8), i2i=sampling("Euler", 8),
                     shift=True, fps=16)
        wan_fast = Preset("Wan Fast", "wan", t2i=sampling("Euler", 4), hr=sampling("Euler", 4),
                          i2i=sampling("Euler", 4))
        self.main_entry.ALL_PRESETS = {p.name: p for p in (h3, ph3, h3i, turbo, wan, wan_fast)}
        self.main_entry.DEFAULTS = {p.arch: p for p in (h3, ph3, h3i, wan)}

    def test_preset_arch_by_name(self):
        self.assertTrue(self.presets.uses_registry())
        self.assertEqual(self.presets.preset_arch(), "h3")  # the selected one: a user's own preset of the h3 arch
        self.assertEqual([self.presets.preset_arch(name) for name in ("MiniMax H3", "P-H3-Image", "MiniMax-H3-Image",
                                                                      "Wan 2.2")], ["h3", "ph3", "h3i", "wan"])
        # an arch is not a name, and a name Forge does not have has no arch
        self.assertEqual((self.presets.preset_arch("h3"), self.presets.preset_arch("Gone")), ("", ""))
        self.opts.forge_preset = None
        self.assertEqual(self.presets.preset_arch(), "")

    def test_all_presets_read_at_call_time(self):
        # make_checkpoint_manager_ui rebinds the globals at every UI build
        self.main_entry.ALL_PRESETS = {"MiniMax H3 Turbo": Preset("MiniMax H3 Turbo", "wan", t2i=sampling("Euler", 4),
                                                                  hr=sampling("Euler", 4), i2i=sampling("Euler", 4))}
        self.assertEqual(self.presets.preset_arch(), "wan")
        self.assertEqual(self.presets.preset_values()["steps"], 4)

    def test_preset_values_of_each_part(self):
        self.assertEqual(self.presets.preset_values(),
                         {"sampler": "Res Multistep", "scheduler": "Simple", "steps": 8, "cfg": 1.0, "shift": 6.0})
        self.assertEqual(self.presets.preset_values("hr")["sampler"], "Use same sampler")
        self.assertEqual(self.presets.preset_values("i2i"),
                         {"sampler": "Euler", "scheduler": "Simple", "steps": 12, "cfg": 0.0, "shift": 6.0})
        self.assertEqual(self.presets.preset_values("t2i", "MiniMax H3"),
                         {"sampler": "Res Multistep", "scheduler": "Simple", "steps": 20, "cfg": 1.0, "shift": 12.0})
        self.assertEqual(self.presets.preset_values("i2i", "MiniMax-H3-Image")["sampler"], "H3-Image LCM")
        self.assertEqual((self.presets.preset_values("t2i", "Gone"), self.presets.preset_values("t2i", "h3")), ({}, {}))

    def test_preset_name_of_an_arch(self):
        # the selected preset when it is of the arch, else the arch's own one, under the name the editor keeps
        self.assertEqual(self.presets.preset_name("h3"), "MiniMax H3 Turbo")
        self.assertEqual(self.presets.preset_name("ph3"), "P-H3-Image")
        self.opts.forge_preset = "Wan 2.2"
        self.assertEqual(self.presets.preset_name("h3"), "MiniMax H3")
        # the default one gone from the list (disabled, or renamed in user.json): another preset of the arch
        del self.main_entry.ALL_PRESETS["MiniMax H3"]
        self.assertEqual(self.presets.preset_name("h3"), "MiniMax H3 Turbo")
        self.assertEqual(self.presets.preset_name("flux"), "")

    def test_preset_fps(self):
        self.assertEqual(self.presets.preset_fps("Wan 2.2"), 16)
        # a preset that leaves it at 0 takes its arch's default, as Forge's preset switch does
        self.assertEqual(self.presets.preset_fps("Wan Fast"), 16)
        self.assertEqual([self.presets.preset_fps(name) for name in (None, "MiniMax H3", "P-H3-Image", "Gone")],
                         [0, 0, 0, 0])

    def test_the_controls_right_after_a_preset_switch(self):
        shows = self.presets.shows_preset
        self.main_entry.ALL_PRESETS["Wan 2.2"].t2i.batch_size = 81
        self.assertTrue(shows("Wan 2.2", False, (81, 3, "Euler", "Simple", 1)))
        # one control that is not the preset's: H3's frames, sampler, schedule or CFG still on screen
        for values in ((124, 1, "Euler", "Simple", 1), (81, 1, "Res Multistep", "Simple", 1), (81, 1, "Euler", "Beta", 1),
                       (81, 1, "Euler", "Simple", 7)):
            self.assertFalse(shows("Wan 2.2", False, values), values)
        # img2img has its own values
        self.assertFalse(shows("Wan 2.2", True, (81, 3, "Euler", "Simple", 1)))
        self.assertTrue(shows("Wan 2.2", True, (1, 3, "Euler", "Simple", 1)))
        # no CFG of its own: Forge keeps the one on screen
        self.assertTrue(shows("MiniMax H3 Turbo", True, (1, 1, "Euler", "Simple", 7)))
        self.assertFalse(shows("Gone", False, (81, 3, "Euler", "Simple", 1)))

    def test_entering_h3_when_the_dropdown_already_shows_another_preset(self):
        def entered(*args):
            return self.presets.entered_from_another(*args, lambda checkpoint: checkpoint == "h3.safetensors")

        # the values of one of H3's presets, a user's own included
        self.assertTrue(entered("Wan 2.2", False, (1, 3, "Res Multistep", "Simple", 1)))
        self.assertTrue(entered("Wan 2.2", True, (1, 3, "H3-Image LCM", "Simple", 1)))
        # the user's own values under Wan, an H3 preset in the dropdown, and a name Forge does not have
        self.assertFalse(entered("Wan 2.2", False, (33, 1, "Res Multistep", "Simple", 1)))
        self.assertFalse(entered("MiniMax H3", False, (1, 3, "Res Multistep", "Simple", 1)))
        self.assertFalse(entered("Gone", False, (1, 3, "Res Multistep", "Simple", 1)))
        # another model's preset counts when Forge keeps an H3 checkpoint for it
        self.main_entry.ALL_PRESETS["Wan Fast"].t2i.batch_size = 81
        on_screen = (81, 3, "Euler", "Simple", 1)
        self.assertFalse(entered("Wan 2.2", False, on_screen))
        self.opts.forge_preset_models = {"Wan Fast": {"checkpoint": "wan.safetensors"}}
        self.assertFalse(entered("Wan 2.2", False, on_screen))
        self.opts.forge_preset_models = {"Wan Fast": {"checkpoint": "h3.safetensors"}}
        self.assertTrue(entered("Wan 2.2", False, on_screen))
        self.assertFalse(entered("Wan Fast", False, on_screen))

    def test_the_values_of_a_preset_for_the_tab(self):
        turbo = self.main_entry.ALL_PRESETS["MiniMax H3 Turbo"]
        self.assertIs(self.presets.preset_sampling("MiniMax H3 Turbo", False), turbo.t2i)
        self.assertIs(self.presets.preset_sampling("MiniMax H3 Turbo", True), turbo.i2i)
        self.assertIsNone(self.presets.preset_sampling("Gone", False))


class TablesHelperTests(PresetCase):
    """Before the registry the selected preset is the arch, and its values are the options of Settings' preset page."""

    def setUp(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "wan": 2, "h3": 3, "ph3": 4})
        self.opts = types.SimpleNamespace(
            forge_preset="h3", h3_t2i_sampler="Euler", h3_t2i_scheduler="Beta", h3_t2i_step=8, h3_t2i_cfg=1.0,
            h3_t2i_dcfg=6.0, h3_t2i_hr_step=4, h3_t2i_hr_cfg=1.0, h3_t2i_hr_dcfg=6.0, h3_i2i_sampler="Res Multistep",
            h3_i2i_scheduler="Simple", h3_i2i_step=12, h3_i2i_cfg=0.0, h3_i2i_dcfg=10.0, ph3_t2i_sampler="Euler",
            ph3_t2i_step=8)
        forge = forge_stubs.module("modules_forge.presets", PresetArch=PresetArch, register=lambda templates: None,
                                   is_video=lambda arch: 16 if arch == "wan" else 1)
        # no main_entry here: the tables' path must not reach for ALL_PRESETS
        self.presets = self.load({"modules_forge.presets": forge,
                                  "modules.shared": forge_stubs.module("modules.shared", opts=self.opts)})

    def test_the_name_is_the_arch(self):
        self.assertFalse(self.presets.uses_registry())
        self.assertEqual(self.presets.preset_arch(), "h3")
        self.assertEqual(self.presets.preset_arch("wan"), "wan")
        self.assertEqual(self.presets.preset_name("ph3"), "ph3")
        self.opts.forge_preset = None
        self.assertEqual(self.presets.preset_arch(), "")  # as getattr(shared.opts, "forge_preset", None) != "h3"

    def test_preset_values_from_the_options(self):
        self.assertEqual(self.presets.preset_values(),
                         {"sampler": "Euler", "scheduler": "Beta", "steps": 8, "cfg": 1.0, "shift": 6.0})
        # Hires. fix: no sampler or scheduler of its own in the tables
        self.assertEqual(self.presets.preset_values("hr"),
                         {"sampler": None, "scheduler": None, "steps": 4, "cfg": 1.0, "shift": 6.0})
        self.assertEqual(self.presets.preset_values("i2i")["shift"], 10.0)
        # ph3 has no Shift slider, so no dcfg option
        self.assertEqual(self.presets.preset_values("t2i", "ph3"),
                         {"sampler": "Euler", "scheduler": None, "steps": 8, "cfg": None, "shift": None})
        self.assertEqual(self.presets.preset_values("t2i", "sd"), {})

    def test_preset_fps_is_is_video(self):
        self.assertEqual((self.presets.preset_fps("wan"), self.presets.preset_fps("h3"), self.presets.preset_fps()),
                         (16, 1, 1))

    def test_no_telling_what_a_preset_switch_put_on_screen(self):
        self.assertFalse(self.presets.shows_preset("h3", False, (1, 1, "Euler", "Beta", 1)))
        self.assertFalse(self.presets.entered_from_another("wan", False, (1, 1, "Euler", "Beta", 1), bool))
        self.assertIsNone(self.presets.preset_sampling("wan", False))


if __name__ == "__main__":
    unittest.main()
