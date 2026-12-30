"""Optional real Gradio 4.40 build; no web server, GPU or Forge installation."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from test_contracts import AUDIO_VAE, DIT, TE, VIDEO_VAE, checkpoint


@unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio is optional for CPU tests")
class GradioSmoke(unittest.TestCase):
    def test_forge_selectors_created_after_generation_interfaces(self):
        import gradio as gr

        from forge_h3 import ui
        ui.reset()
        self.addCleanup(ui.reset)
        interfaces = []
        for tab in ("txt2img", "img2img"):
            with gr.Blocks() as interface:
                native = [gr.Slider(1, 8, value=1, elem_id=f"{tab}_batch_size"),
                          gr.Slider(1, 128, value=1, elem_id=f"{tab}_batch_count"),
                          gr.Dropdown(["Euler"], value="Euler", elem_id=f"{tab}_sampling"),
                          gr.Dropdown(["Simple"], value="Simple", elem_id=f"{tab}_scheduler"),
                          gr.Slider(1, 24, value=1, elem_id=f"{tab}_cfg_scale")]
                for component in native:
                    ui.capture(component)
                ui.Panel(tab == "img2img")
            interfaces.append(interface)
        # Forge calls ui_tabs before the outer Blocks creates the model selectors.
        ui.bind_all()
        self.assertFalse(any(panel.bound for panel in ui.PANELS))
        with gr.Blocks() as demo:
            for interface in interfaces:
                interface.render()
            preset = gr.Dropdown(["sd"], value="sd", elem_id="forge_ui_preset")
            checkpoint_selector = gr.Dropdown(["H3"], value="H3", elem_id="setting_sd_model_checkpoint")
            module_selector = gr.Dropdown([], multiselect=True, elem_id="setting_sd_modules")
            for component in (preset, checkpoint_selector, module_selector):
                ui.capture(component)
            self.assertTrue(all(panel.bound for panel in ui.PANELS))
            handlers = len(demo.fns)
            ui.capture(module_selector)
            self.assertEqual(len(demo.fns), handlers)
        self.assertEqual(len({id(fn.fn) for fn in demo.fns.values()
                              if getattr(fn.fn, "__name__", "") == "update"}), 2)

    def test_panels_start_hidden_where_forge_makes_them_hidden_in_place(self):
        # Forge's Gradio 6 port creates anything with visible=False and an elem_id as visible="hidden", and such a panel
        # misses the update that shows it when the checkpoint was chosen before the tab was first opened
        import gradio as gr

        from forge_h3 import ui
        ui.reset()
        self.addCleanup(ui.reset)

        def port(original):
            def init(component, *args, **kwargs):
                original(component, *args, **kwargs)
                if kwargs.get("visible") is False and kwargs.get("elem_id"):
                    component.visible = "hidden"
            return init

        with patch.object(gr.Accordion, "__init__", port(gr.Accordion.__init__)), \
                patch.object(gr.Column, "__init__", port(gr.Column.__init__)), \
                patch.object(gr.Markdown, "__init__", port(gr.Markdown.__init__)), gr.Blocks():
            ui.capture(gr.Slider(1, 8, value=1, elem_id="txt2img_batch_size"))
            panel = ui.Panel(False)
            for component in (panel.accordion, panel.frames, panel.blank_accordion, panel.reference_media,
                              ui.COMPONENTS["txt2img_h3_duration"]):
                self.assertIs(component.visible, False, component.elem_id)

    def test_panel_labels_are_unique_for_ui_config(self):
        # Forge's ui_loadsave keys saved values by tab and label (accordions left out): two inputs with one label
        # share a value, which once turned the second control on by itself
        import gradio as gr

        from forge_h3 import ui
        from forge_h3.integration import CONTROL2_OFF
        ui.reset()
        self.addCleanup(ui.reset)
        for is_img2img in (False, True):
            with gr.Blocks() as interface:
                panel = ui.Panel(is_img2img)
            labels = []

            def walk(block):
                if hasattr(block, "children"):
                    for child in block.children:
                        walk(child)
                elif getattr(block, "label", None) is not None:
                    labels.append(block.label)

            walk(interface)
            self.assertEqual(sorted({label for label in labels if labels.count(label) > 1}), [])
            self.assertEqual(panel.preprocessor2.value, CONTROL2_OFF)

    def test_the_blank_reference_follows_the_media_inputs_and_pastes_from_the_infotext(self):
        import gradio as gr

        from forge_h3 import integration, ui
        ui.reset()
        self.addCleanup(ui.reset)
        for is_img2img in (False, True):
            with gr.Blocks():
                panel = ui.Panel(is_img2img)
            # where the script hands them to integration.process, after what panel_media takes
            self.assertEqual(panel.inputs[integration.PANEL_BLANK], [panel.blank, panel.blank_from, panel.blank_to])
            self.assertEqual(integration.PANEL_BLANK.start, 3 + 22)
            self.assertEqual((panel.blank.value, panel.blank_from.value, panel.blank_to.value), (False, 33, 100))
            self.assertFalse(panel.blank_accordion.visible)
            (box, ticked), (start, start_value), (end, end_value), (sound, sound_value) = panel.infotext_fields
            # Better sound: the script's last argument, pasted back only when it ran
            self.assertEqual(panel.inputs[integration.PANEL_BETTER_SOUND], panel.better_sound)
            self.assertEqual(len(panel.inputs), integration.PANEL_BETTER_SOUND + 1)
            self.assertIs(sound, panel.better_sound)
            self.assertFalse(panel.better_sound.value)
            self.assertEqual((sound_value({"H3 Better sound": "on"}), sound_value({})), (True, None))
            self.assertEqual((box, start, end), (panel.blank, panel.blank_from, panel.blank_to))
            pasted = {"H3 Blank reference": "0-50%"}
            self.assertEqual((ticked(pasted), start_value(pasted), end_value(pasted)), (True, 0.0, 50.0))
            off = {"H3 Blank reference": "off"}
            self.assertEqual((ticked(off), start_value(off), end_value(off)), (False, None, None))
            # an infotext without the entry leaves the panel as it is (None: Forge skips the field)
            self.assertEqual((ticked({}), start_value({}), end_value({})), (None, None, None))

    def test_the_mode_line_and_the_last_frame_follow_the_inputs(self):
        import gradio as gr

        from forge_h3 import integration, keyframes, ui
        ui.reset()
        self.addCleanup(ui.reset)
        with gr.Blocks() as demo:
            for elem_id in ("batch_size", "batch_count", "cfg_scale"):
                ui.capture(gr.Slider(1, 128, value=1, elem_id=f"img2img_{elem_id}"))
            for elem_id in ("sampling", "scheduler"):
                ui.capture(gr.Dropdown(["Euler"], value="Euler", elem_id=f"img2img_{elem_id}"))
            panel = ui.Panel(True)
            # ImageStitch Integrated comes after the panel: its switch, then its gallery
            switch = gr.Checkbox(label=keyframes.IMAGE_STITCH, elem_id="input-accordion-7-checkbox")
            gallery = gr.Gallery(elem_id="script_img2img_imagestitch_integrated_ref_latent")
            for component in (switch, gallery):
                ui.capture(component)
            upload, clear = gr.Image(label=ui.STITCH_UPLOAD), gr.Button("Clear All References")
            for component in (upload, clear):
                ui.capture(component)
            for elem_id in ("setting_sd_model_checkpoint", "setting_sd_modules"):
                ui.capture(gr.Dropdown([], elem_id=elem_id))
        self.assertTrue(panel.bound)
        watched = {trigger[0] for fn in demo.fns.values() if fn.fn == panel.describe for trigger in fn.targets}
        self.assertTrue({switch._id, gallery._id, upload._id, panel.last_frame._id, panel.guide_video._id,
                         panel.control_mask._id} <= watched)
        self.assertIn(clear._id, {trigger[0] for fn in demo.fns.values() for trigger in fn.targets})
        # the browser's counts take the 5th and 6th places, and the two pictures come last
        inputs = next(fn.inputs for fn in demo.fns.values() if fn.fn == panel.describe)
        self.assertEqual(inputs[4:6] + inputs[11:], [panel.pictures, panel.has_last, gallery, panel.last_frame])
        self.assertEqual(len(inputs), ui.DESCRIBE_INPUTS)
        self.assertEqual(panel.inputs[integration.PANEL_FRAMES], [panel.last_frame, panel.instruction])
        self.assertEqual((panel.instruction.value, panel.frames.visible), (True, False))

        def describe(saved, output="Video", frames=124, stitch=True, pictures=0, last=False):
            return panel.describe(saved, output, frames, stitch, pictures, last, None, None, None, None, None)

        h3 = {"active": True, "variant": "h3", "mode": "fl2va"}
        text, frames = describe(h3, last=True)
        self.assertEqual((text, frames["visible"]), ("**Mode:** First and last frame, 5.17 s", True))
        # a picture in a gallery that is off does not count; with both, the line says which one is used
        self.assertEqual(describe(h3, stitch=False, pictures=1)[0], "**Mode:** First frame, 5.17 s")
        self.assertIn(ui.BOTH_LAST_FRAMES, describe(h3, pictures=1, last=True)[0])
        text, frames = describe({**h3, "mode": "ref2va"}, pictures=2)
        self.assertEqual((text, frames["visible"]), ("**Mode:** References (3 pictures), 5.17 s", False))
        # the image models make stills whatever Output still says
        text, frames = describe({**h3, "variant": "h3-image"})
        self.assertEqual((text, frames["visible"]), ("**Mode:** Still image edited from 1 picture", False))
        self.assertEqual(describe({"active": False})[0], "")

    def test_real_blocks_build_and_model_switching(self):
        import gradio as gr

        from forge_h3 import ui
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            dit = checkpoint(root / "community.safetensors", DIT)
            components = [checkpoint(root / (name + ".safetensors"), tensors)
                          for name, tensors in (("encoder", TE), ("video", VIDEO_VAE), ("audio", AUDIO_VAE))]
            processor = root / "processor"
            processor.mkdir()
            (processor / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2TokenizerFast"}')
            (processor / "preprocessor_config.json").write_text('{"processor_class":"Qwen3VLProcessor"}')
            (processor / "tokenizer.json").write_text('{}')
            info = types.SimpleNamespace(filename=str(dit), title="Community", name="Community")
            modules = types.ModuleType("modules")
            # the h3 preset as the user saved it in Settings (issue #5); img2img left at its defaults
            modules.shared = types.SimpleNamespace(opts=types.SimpleNamespace(
                h3_processor_dir=str(processor), h3_t2i_sampler="Euler", h3_t2i_scheduler="Automatic", h3_t2i_cfg=3.5))
            modules.paths = types.SimpleNamespace(models_path=str(root))
            modules.sd_models = types.SimpleNamespace(checkpoint_aliases={"Community": info}, checkpoints_list={"Community": info},
                                                      get_closet_checkpoint_match={"Community": info}.get)
            forge = types.ModuleType("modules_forge")
            forge.main_entry = types.SimpleNamespace(module_list={p.name: str(p) for p in components})
            presets = types.ModuleType("modules_forge.presets")
            presets.is_video = lambda preset: 16 if preset == "wan" else 1
            with patch.dict(sys.modules, {"modules": modules, "modules_forge": forge, "modules_forge.presets": presets}):
                ui.reset()
                with gr.Blocks() as demo:
                    ckpt = gr.Dropdown(["Regular", "Community"], value="Regular", elem_id="setting_sd_model_checkpoint")
                    mods = gr.Dropdown([p.name for p in components], value=[p.name for p in components], multiselect=True, elem_id="setting_sd_modules")
                    preset = gr.Dropdown(["sd", "wan"], value="sd", elem_id="forge_ui_preset")
                    ui.capture(ckpt)
                    ui.capture(mods)
                    ui.capture(preset)
                    native = []
                    for tab in ("txt2img", "img2img"):
                        panel_native = [gr.Slider(1, 8, value=2, step=1, label="Batch Size", elem_id=f"{tab}_batch_size"),
                                        gr.Slider(1, 128, value=1, step=1, elem_id=f"{tab}_batch_count"),
                                        gr.Dropdown(["Euler", "DPM++ 2M"], value="DPM++ 2M", elem_id=f"{tab}_sampling"),
                                        gr.Dropdown(["Automatic", "Simple"], value="Automatic", elem_id=f"{tab}_scheduler"),
                                        gr.Slider(1, 24, value=7, elem_id=f"{tab}_cfg_scale")]
                        for component in panel_native:
                            ui.capture(component)
                        native.append(panel_native)
                        if tab == "txt2img":
                            # Forge's InputAccordion: an accordion and the hidden checkbox Forge reads
                            with gr.Accordion("Hires. fix", elem_id="txt2img_hr") as hires:
                                pass
                            ui.capture(hires)
                            ui.capture(gr.Checkbox(value=True, visible=False, elem_id="txt2img_hr-checkbox"))
                            # the Refiner, as Forge Neo's processing script names it
                            with gr.Accordion("Refiner", elem_id="txt2img_enable") as refiner:
                                pass
                            ui.capture(refiner)
                            ui.capture(gr.Checkbox(value=False, visible=False, elem_id="txt2img_enable-checkbox"))
                        ui.Panel(tab == "img2img")
                    self.assertEqual(ui.bind_all(), [])
                self.assertTrue(all(p.bound for p in ui.PANELS))
                self.assertTrue(demo.config["dependencies"])
                fn = next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "update")
                enter = fn("Community", "Video", [p.name for p in components], {"active": False}, 2, 1, "DPM++ 2M", "Automatic", 7, "sd")
                self.assertTrue(enter[0]["visible"])
                self.assertEqual([enter[i]["value"] for i in (11, 12, 13)], ["Euler", "Automatic", 3.5])
                self.assertEqual(ui.preset_settings("img2img"), ("Res Multistep", "Simple", 1.0))
                modules.shared.opts.h3_t2i_cfg = 0
                self.assertIsNone(ui.preset_settings("txt2img")[2])
                modules.shared.opts.h3_t2i_cfg = 3.5
                self.assertEqual((enter[9]["label"], enter[9]["value"], enter[9]["step"]), ("Frames", 124, 17))
                # a Community (FL2VA) checkpoint keeps the Ref2VA reference audio hidden
                self.assertFalse(enter[8]["visible"])
                still = fn("Community", "Still image", [p.name for p in components], enter[7], 124, 1, "Euler", "Simple", 1, "sd")
                self.assertFalse(still[1]["visible"])
                # the audio shift belongs to the sound: hidden with it for Still image
                self.assertTrue(enter[2]["visible"])
                self.assertFalse(still[2]["visible"])
                # so does the soundtrack choice
                self.assertTrue(enter[3]["visible"])
                self.assertFalse(still[3]["visible"])
                self.assertFalse(still[9]["visible"])
                leave = fn("Regular", "Video", [], still[7], 124, 1, "Euler", "Simple", 1, "sd")
                self.assertEqual(leave[9]["value"], 2)
                self.assertEqual(leave[11]["value"], "DPM++ 2M")
                self.assertFalse(leave[0]["visible"])
                enter_wan = fn("Community", "Video", [p.name for p in components], {"active": False}, 129, 1, "Euler", "Simple", 1, "wan")
                leave_wan = fn("Regular", "Video", [], enter_wan[7], 124, 1, "Euler", "Simple", 1, "wan")
                self.assertEqual((leave_wan[9]["maximum"], leave_wan[9]["step"], leave_wan[9]["label"]), (241, 16, "Frames"))
                self.assertEqual(leave_wan[9]["value"], 129)
                # leaving H3 through another UI preset (issue #18): Forge's preset switch has already applied that
                # preset's Batch Size, sampler, schedule and CFG, so only what H3 hides comes back: Batch Count, and
                # the visibility of Batch Size
                enter_sd = fn("Community", "Video", [p.name for p in components], {"active": False}, 2, 3, "DPM++ 2M", "Automatic", 7, "sd")
                self.assertEqual((enter_sd[10]["value"], enter_sd[10]["visible"]), (1, False))
                to_wan = fn("Regular", "Video", [], enter_sd[7], 81, 1, "Euler", "Simple", 5, "wan")
                self.assertEqual(to_wan[10]["value"], 3)
                self.assertTrue(to_wan[10]["visible"])
                self.assertEqual(to_wan[9], {"visible": True, "__type__": "update"})
                for index in (11, 12, 13):
                    self.assertEqual(to_wan[index], {"__type__": "update"})
                self.assertNotIn("native", to_wan[7])
                self.assertNotIn("native_preset", to_wan[7])
                self.assertFalse(to_wan[0]["visible"])
                # the UI preset stays free: switching it is how the user leaves H3, and "h3" is a preset of its own
                self.assertNotIn("interactive", enter_wan[14])
                self.assertNotIn("interactive", leave_wan[14])
                # Hires. fix is hidden and turned off with H3, shown again after
                self.assertEqual((enter[15]["visible"], enter[16]["value"]), (False, False))
                self.assertEqual((enter[17]["visible"], enter[18]["value"]), (False, False))
                self.assertTrue(leave[15]["visible"] and leave[17]["visible"])
                self.assertNotIn("value", leave[16])
                ui.reset()

    def test_preset_settings_with_the_preset_registry(self):
        # Forge Neo's preset registry: the selected preset is a name, its values are the preset's own
        from forge_h3 import ui

        def preset(name, arch, sampler, scheduler, cfg, i2i_cfg=None):
            def part(cfg):
                return types.SimpleNamespace(sampler=sampler, scheduler=scheduler, step=8, cfg=cfg, shift=6.0)
            return types.SimpleNamespace(name=name, arch=arch, t2i=part(cfg), hr=part(cfg),
                                         i2i=part(cfg if i2i_cfg is None else i2i_cfg), fps=0)

        h3 = preset("MiniMax H3", "h3", "Res Multistep", "Simple", 1.0)
        turbo = preset("MiniMax H3 Turbo", "h3", "Euler", "Beta", 3.5, i2i_cfg=0.0)
        ph3 = preset("P-H3-Image", "ph3", "Euler", "Simple", 1.0)
        wan = preset("Wan 2.2", "wan", "Euler", "Simple", 5.0)
        modules = types.ModuleType("modules")
        modules.shared = types.SimpleNamespace(opts=types.SimpleNamespace(forge_preset="MiniMax H3 Turbo"))
        forge = types.ModuleType("modules_forge")
        forge.main_entry = types.SimpleNamespace(ALL_PRESETS={p.name: p for p in (h3, turbo, ph3, wan)},
                                                 DEFAULTS={p.arch: p for p in (h3, ph3, wan)})
        presets = types.ModuleType("modules_forge.presets")
        presets.register_arch = lambda arch, preset: None
        with patch.dict(sys.modules, {"modules": modules, "modules_forge": forge, "modules_forge.presets": presets}):
            # the selected preset when it is of the h3 arch (a user's own), a CFG of 0 keeping the one on screen
            self.assertEqual(ui.preset_settings("txt2img"), ("Euler", "Beta", 3.5))
            self.assertEqual(ui.preset_settings("img2img"), ("Euler", "Beta", None))
            # the files switching to P-H3-Image bring the ph3 arch's own preset
            self.assertEqual(ui.preset_settings("txt2img", ui.PH3_PRESET), ("Euler", "Simple", 1.0))
            # another arch selected: the h3 arch's own preset
            modules.shared.opts.forge_preset = "Wan 2.2"
            self.assertEqual(ui.preset_settings("txt2img"), ("Res Multistep", "Simple", 1.0))
            # no preset of the arch at all: the reference workflows'
            self.assertEqual(ui.preset_settings("txt2img", ui.H3I_PRESET), ("H3-Image LCM", "Simple", 1.0))


NOTHING = {"__type__": "update"}
WAN = (81, 1, "Euler", "Simple", 5)  # what Forge's preset switch puts on screen for the Wan preset below


@unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio is optional for CPU tests")
class PresetSwitchTests(unittest.TestCase):
    """What the H3 panel does to Forge's own controls when H3 is left through another UI preset, with Forge Neo's preset
    registry."""

    def setUp(self):
        import gradio as gr

        from forge_h3 import ui

        def preset(name, arch, fps, *values):
            part = types.SimpleNamespace(**dict(zip(("batch_size", "sampler", "scheduler", "cfg", "step", "shift"), values)))
            return types.SimpleNamespace(name=name, arch=arch, t2i=part, hr=part, i2i=part, fps=fps)

        every = [preset("SD", "sd", 0, 1, "DPM++ 2M", "Automatic", 7, 30, 1.0),
                 preset("Wan 2.2", "wan", 16, 81, "Euler", "Simple", 5, 20, 8.0),
                 preset("MiniMax H3", "h3", 0, 1, "Res Multistep", "Simple", 1.0, 20, 12.0)]
        forge = types.ModuleType("modules_forge")
        forge.main_entry = types.ModuleType("modules_forge.main_entry")
        forge.main_entry.ALL_PRESETS = {p.name: p for p in every}
        forge.main_entry.DEFAULTS = {p.arch: p for p in every}
        forge.presets = types.ModuleType("modules_forge.presets")
        forge.presets.register_arch = lambda arch, preset: None
        modules = types.ModuleType("modules")
        # Forge stores a checkpoint per preset, so another model's can hold an H3 one
        modules.shared = types.SimpleNamespace(opts=types.SimpleNamespace(forge_preset="MiniMax H3", forge_preset_models={
            "SD": {"checkpoint": "h3"}, "Wan 2.2": {"checkpoint": "other"}}))
        patches = [patch.dict(sys.modules, {"modules": modules, "modules_forge": forge, "modules_forge.presets": forge.presets,
                                            "modules_forge.main_entry": forge.main_entry}),
                   patch.object(ui, "checkpoint_info", lambda value: types.SimpleNamespace(filename=value)),
                   patch.object(ui, "inspect_model", lambda filename: types.SimpleNamespace(role="dit")
                                if filename == "h3" else None),
                   patch.object(ui, "upscaler_names", lambda: [ui.UPSCALE_OFF]),
                   patch("forge_h3.integration.module_paths", lambda values: []),
                   patch("forge_h3.models.resolve_components", side_effect=ui.H3Error("not in this test"))]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        ui.reset()
        self.addCleanup(ui.reset)
        with gr.Blocks() as demo:
            for component in (gr.Slider(1, 8, value=1, step=1, label="Batch Size", elem_id="txt2img_batch_size"),
                              gr.Slider(1, 128, value=1, step=1, label="Batch Count", elem_id="txt2img_batch_count"),
                              gr.Dropdown(["Euler", "DPM++ 2M", "Res Multistep"], elem_id="txt2img_sampling"),
                              gr.Dropdown(["Automatic", "Simple"], elem_id="txt2img_scheduler"),
                              gr.Slider(1, 24, value=7, elem_id="txt2img_cfg_scale")):
                ui.capture(component)
            panel = ui.Panel(False)
            for component in (gr.Dropdown([p.name for p in every], elem_id="forge_ui_preset"),
                              gr.Dropdown(["h3", "other"], elem_id="setting_sd_model_checkpoint"),
                              gr.Dropdown([], multiselect=True, elem_id="setting_sd_modules")):
                ui.capture(component)
        self.assertTrue(panel.bound)
        self.update = next(fn.fn for fn in demo.fns.values() if getattr(fn.fn, "__name__", "") == "update")

    def call(self, checkpoint, saved, native, preset, output="Video"):
        """(saved, the five native updates: batch size, batch count, sampler, schedule, CFG)"""
        result = self.update(checkpoint, output, [], saved, *native, preset)
        self.assertEqual(result[0]["visible"], checkpoint == "h3")
        return result[7], result[9:14]

    def assert_wan(self, native):
        """The Wan preset on screen, with the user's Batch Count back."""
        self.assertEqual([update.get("value") for update in native], [81, 3, "Euler", "Simple", 5])
        self.assertEqual((native[0]["label"], native[0]["maximum"], native[0]["step"], native[0]["visible"]),
                         ("Frames", 241, 16, True))
        self.assertTrue(native[1]["visible"])

    def test_another_preset_ends_with_its_own_values(self):
        for output in ("Video", "Still image"):  # Still image hides Batch Size / Frames, and Forge leaves it hidden
            with self.subTest(output=output):
                saved, native = self.call("h3", {"active": False}, (2, 3, "DPM++ 2M", "Automatic", 7), "SD", output)
                self.assertEqual(native[0]["visible"], output == "Video")
                saved, native = self.call("other", saved, WAN, "Wan 2.2", output)
                self.assert_wan(native)
                # the module change that follows the checkpoint's leaves everything alone
                self.assertEqual(self.call("other", saved, (81, 3, *WAN[2:]), "Wan 2.2", output)[1], [NOTHING] * 5)

    def test_two_quick_preset_switches(self):
        # entered with the dropdown still on H3's preset or already on Wan's, and left with Wan's values on screen or
        # with what H3 sets on entering, which reached it after Wan's
        for entered in ("MiniMax H3", "Wan 2.2"):
            for on_screen in (WAN, (124, 1, "Res Multistep", "Simple", 1), (5, 1, "Res Multistep", "Simple", 1)):
                for output in ("Video", "Still image"):
                    with self.subTest(entered=entered, on_screen=on_screen, output=output):
                        saved, _ = self.call("h3", {"active": False}, (1, 3, "Res Multistep", "Simple", 1), entered, output)
                        self.assert_wan(self.call("other", saved, on_screen, "Wan 2.2", output)[1])

    def test_a_quick_switch_from_another_models_preset_that_keeps_an_h3_checkpoint(self):
        # the snapshot has SD's values and Wan's name
        for on_screen in (WAN, (124, 1, "Res Multistep", "Simple", 1)):
            with self.subTest(on_screen=on_screen):
                saved, _ = self.call("h3", {"active": False}, (1, 3, "DPM++ 2M", "Automatic", 7), "Wan 2.2")
                self.assert_wan(self.call("other", saved, on_screen, "Wan 2.2")[1])

    def test_a_preset_forge_does_not_have_only_gets_back_what_h3_hides(self):
        saved, _ = self.call("h3", {"active": False}, (2, 3, "DPM++ 2M", "Automatic", 7), "SD", "Still image")
        _, native = self.call("other", saved, WAN, "Gone", "Still image")
        self.assertEqual(native[0], {"visible": True, **NOTHING})
        self.assertEqual((native[1]["value"], native[1]["visible"]), (3, True))
        self.assertEqual(native[2:], [NOTHING] * 3)

    def test_leaving_through_the_checkpoint_restores_everything(self):
        # no preset switch: H3's values are still on screen, so what was there before H3 comes back
        for preset, before in (("Wan 2.2", (33, 2, "DPM++ 2M", "Automatic", 7)), ("MiniMax H3", (4, 2, "Euler", "Simple", 3))):
            with self.subTest(preset=preset):
                saved, _ = self.call("h3", {"active": False}, before, preset)
                _, native = self.call("other", saved, (124, 1, "Res Multistep", "Simple", 1), preset)
                self.assertEqual(tuple(update["value"] for update in native), before)
                self.assertTrue(native[0]["visible"] and native[1]["visible"])


if __name__ == "__main__":
    unittest.main()
