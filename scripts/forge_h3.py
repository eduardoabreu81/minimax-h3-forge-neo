"""Forge Neo and reForge discover this always-on script when the extension is installed."""

import sys
import traceback
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import script_callbacks, scripts, shared

from forge_h3 import integration, reforge, ui
from forge_h3.native import compat

ENABLED = False
# reForge (Panchovix) runs H3 itself: there the extension adds what it lacks (forge_h3/reforge.py)
REFORGE = reforge.available()

_problems = (reforge if REFORGE else compat).check()

if _problems:
    (reforge if REFORGE else compat).report(_problems)
else:
    try:
        if REFORGE:
            reforge.apply()
        else:
            from forge_h3.native import patches

            patches.apply()
        ENABLED = True
    except Exception:
        print(f"[MiniMax H3] failed to enable, {'reForge' if REFORGE else 'Forge Neo'} is unchanged:")
        traceback.print_exc()

if ENABLED and not REFORGE:
    try:
        from forge_h3.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[MiniMax H3] could not add its UI presets: {e}")


class Script(scripts.Script):
    sorting_priority = 10
    create_group = False

    def title(self):
        return "MiniMax H3"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if ENABLED else False

    def ui(self, is_img2img):
        self.panel = ui.Panel(is_img2img)
        self.infotext_fields = ([(self.panel.audio_shift, "H3 Audio shift")] + self.panel.infotext_fields
                                + self.panel.frame_infotext_fields)
        return self.panel.inputs

    def before_process(self, p, output="Video", include_audio=True, audio_shift=3.0, *media):
        # the panel's reference and guide media, and its Last frame (integration.panel_media, panel_frames)
        integration.script_before_process(p, output, include_audio, audio_shift, *media)

    def process(self, p, *args):
        # the panel's Blank reference; an API call that sends fewer arguments gets the defaults
        integration.process(p, *args[integration.PANEL_BLANK])

    def process_before_every_sampling(self, p, *args, **kwargs):
        integration.before_sampling(p, kwargs["noise"])

    def post_sample(self, p, ps, *args):
        integration.after_sampling(p)

    def postprocess(self, p, processed, *args):
        integration.postprocess(p, processed)


if REFORGE:
    from forge_h3 import reforge_ui

    class Script(scripts.Script):  # noqa: F811 - the one above is Forge Neo's
        """reForge: the fields it has no control for, and the steps around its own generation."""

        sorting_priority = 10
        create_group = False
        media_tabs = ("video",)  # reForge's Video tab too

        def title(self):
            return reforge.SCRIPT_TITLE

        def show(self, is_img2img):
            return scripts.AlwaysVisible if ENABLED else False

        def ui(self, is_img2img):
            tab = self.tabname if self.tabname in scripts.MEDIA_TABS else "img2img" if is_img2img else "txt2img"
            self.panel = reforge_ui.Panel(tab)
            self.infotext_fields = self.panel.infotext_fields
            return self.panel.inputs

        def process(self, p, *args):
            reforge.start(p, args)

        def process_before_every_sampling(self, p, *args, **kwargs):
            reforge.before_sampling(p)

        def postprocess(self, p, processed, *args):
            reforge.finish()


def settings():
    section = ("forge_h3", "MiniMax H3")
    shared.opts.add_option("h3_ffmpeg_path", shared.OptionInfo("", "H3 FFmpeg executable (empty = automatic)", section=section))
    if not REFORGE:  # reForge saves its videos itself
        shared.opts.add_option(integration.JSON_SETTING,
                               shared.OptionInfo(True, "[H3] Save the settings in a .json file next to each video", section=section)
                               .info("they are always inside the video too"))
    import gradio as gr

    shared.opts.add_option(integration.OUTPUT_SCALE_SETTING,
                           shared.OptionInfo("1", "[H3] Output scale", gr.Radio,
                                             {"choices": list(integration.OUTPUT_SCALES)}, section=section)
                           .info("still images only: shrinks the decoded picture with an exact area filter, for less "
                                 "pixel-level grit; from 16 MP, 3/4 gives 9 MP, 2/3 gives 7 MP, 1/2 gives 4 MP"))
    shared.opts.add_option(integration.SMALL_SIZE_SETTING,
                           shared.OptionInfo(integration.SMALL_SIZE_CANVAS, "[H3] MiniMax-H3-Image below 4 MP", gr.Radio,
                                             {"choices": list(integration.SMALL_SIZES)}, section=section)
                           .info("MiniMax-H3-Image works from about 4 MP: a smaller Width x Height is generated at 4 MP "
                                 "with the same proportions and shrunk to the size asked with an exact area filter (as "
                                 "Wan2GP does), or generated as asked; the infotext records the size generated"))
    # the H3-Image LCM sampler's fresh-noise scale at its first and last noise step (native/lcm.py, aoleg's fork)
    from forge_h3.native import lcm
    low, high = lcm.S_NOISE_RANGE
    noise_slider = {"minimum": low, "maximum": high, "step": 0.05}
    shared.opts.add_option(lcm.S_NOISE_START_SETTING,
                           shared.OptionInfo(lcm.S_NOISE_START, "[H3] LCM noise, first step", gr.Slider, noise_slider,
                                             section=section, infotext=lcm.S_NOISE_START_INFOTEXT)
                           .info("H3-Image LCM sampler: the fresh noise added after the first step, as a multiple of "
                                 "the step's sigma; above 1 adds fine detail, below 1 smooths"))
    shared.opts.add_option(lcm.S_NOISE_END_SETTING,
                           shared.OptionInfo(lcm.S_NOISE_END, "[H3] LCM noise, last step", gr.Slider, noise_slider,
                                             section=section, infotext=lcm.S_NOISE_END_INFOTEXT)
                           .info("H3-Image LCM sampler: the same at the last step that adds noise; the steps between "
                                 "run linearly from first to last. Set both alike for a flat scale"))
    if REFORGE:
        reforge.add_settings(section)


if ENABLED or not REFORGE:
    script_callbacks.on_ui_settings(settings)
# a rebuilt UI starts with no panels: the ones of a previous build can never bind again
if REFORGE:
    script_callbacks.on_before_ui(reforge_ui.reset)
    script_callbacks.on_after_component(reforge_ui.capture)
    script_callbacks.on_script_unloaded(reforge_ui.reset)
else:
    script_callbacks.on_before_ui(ui.reset)
    script_callbacks.on_after_component(ui.capture)
    script_callbacks.on_ui_tabs(ui.bind_all)
    script_callbacks.on_app_started(ui.check_bindings)
    script_callbacks.on_script_unloaded(ui.reset)
