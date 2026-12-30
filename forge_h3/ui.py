"""Small H3 accordion and native-control events for Forge's Gradio interface."""

import html
import logging
import time

import gradio as gr

from . import blank_reference, frame_line
from .contracts import (
    BETTER_SOUND_INFOTEXT,
    DEFAULT_FRAMES,
    FPS,
    H3,
    H3_IMAGE,
    MAX_REF_AUDIOS,
    MAX_REF_VIDEOS,
    PH3_IMAGE,
    STILL_VARIANTS,
    H3Error,
)
from .integration import checkpoint_info
from .keyframes import IMAGE_STITCH
from .models import ROLE_LABELS, inspect_model
from .ui_media import MediaFields
from .ui_state import frame_view, mode_text, preset_frame_view
from .upscale import MAX_SCALE as MAX_UPSCALE
from .upscale import OFF as UPSCALE_OFF
from .upscale import upscaler_names

COMPONENTS = {}
# the UI presets the extension adds (native/presets.py) and the sampler and schedule each starts from
H3_PRESET, PH3_PRESET, H3I_PRESET = "h3", "ph3", "h3i"
PRESET_DEFAULTS = {H3_PRESET: ("Res Multistep", "Simple"), PH3_PRESET: ("Euler", "Simple"),
                   H3I_PRESET: ("H3-Image LCM", "Simple")}
# the preset whose settings each variant brings when the files switch to it
VARIANT_PRESETS = {H3: H3_PRESET, PH3_IMAGE: PH3_PRESET, H3_IMAGE: H3I_PRESET}
STILL_STATUS = {
    PH3_IMAGE: ("P-H3-Image makes still images: from text, or in img2img an edit of the input image with the gallery "
                "pictures as references. Use Euler, 8 steps and CFG 1 (the P-H3-Image UI preset, ph3 on an older "
                "Forge Neo)."),
    H3_IMAGE: ("MiniMax-H3-Image makes still images: from text, or in img2img an edit of the input image with up to 15 "
               "gallery pictures as references. Use the H3-Image LCM sampler, Simple, 6 steps and CFG 1 (the "
               "MiniMax-H3-Image UI preset, h3i on an older Forge Neo), at 2048x2048 or more; with Euler or Heun, use "
               "an H3-Image schedule (8-step, or 8-step softer for a smoother picture)."),
}
NATIVE_CONTROLS = ("batch_size", "batch_count", "sampling", "scheduler", "cfg_scale")
# Forge's InputAccordions that do nothing for H3 video, by elem_id after the tab: Hires. fix, and the Refiner when
# Settings shows it (Forge Neo's processing script names it just "enable"); hidden and turned off while an H3
# checkpoint is selected, shown again after
HIDDEN_ACCORDIONS = ("hr", "enable")
# shown again for the image models, whose Hires. fix runs Regenerate 2K Detail (detail.py)
DETAIL_ACCORDIONS = ("hr",)
PANELS = []
# ImageStitch Integrated's gallery, by elem_id; its switch has a numbered one, so it is told by its label (see capture)
STITCH_GALLERY = "script_{tab}_imagestitch_integrated_ref_latent"
# what else changes that gallery, made after it: the picture to append, which empties once it is in, and the buttons that
# take pictures out. Gradio 4's gallery only reports a change while it stays filled
STITCH_UPLOAD = "Image to Upload"
STITCH_REMOVE = ("Delete Selected Image", "Clear All References")
# the browser counts the pictures (the 5th and 6th of describe's inputs) from the gallery and the Last frame (the 12th and
# 13th), which then stay behind: the server has no picture to read for a line of text. Gradio hands the outputs' values
# after the inputs, and its gallery takes no null
DESCRIBE_INPUTS = 13
COUNT_PICTURES = (f"(...values) => {{ const inputs = values.slice(0, {DESCRIBE_INPUTS}); "
                  "inputs[4] = inputs[11] ? inputs[11].length : 0; inputs[5] = inputs[12] ? 1 : 0; "
                  "inputs[11] = []; inputs[12] = null; return inputs; }")
# seconds for Forge's own handler of those buttons to take the pictures out; Gradio sends it once the first event of the
# click has come back, so the wait is the second one
REMOVE_WAIT = 0.8
BOTH_LAST_FRAMES = "The **Last frame** below is used; the picture in ImageStitch Integrated is left out."
logger = logging.getLogger("forge_h3")


def _in_blocks():
    # Forge also creates components outside the UI build (on page load); events can only be bound inside it
    return gr.context.Context.root_block is not None


def is_h3_checkpoint(value) -> bool:
    info = checkpoint_info(value) if value else None
    try:
        item = inspect_model(info.filename) if info else None
    except H3Error:
        return False
    return item is not None and item.role == "dit"


def capture(component, **kwargs):
    elem_id = getattr(component, "elem_id", None)
    if not elem_id and "stitch_tab" in COMPONENTS:
        name = component.value if isinstance(component, gr.Button) else getattr(component, "label", None)
        if name == STITCH_UPLOAD or name in STITCH_REMOVE:
            COMPONENTS.setdefault(f"{COMPONENTS['stitch_tab']}_{name}", component)
    if elem_id:
        COMPONENTS[elem_id] = component
        if elem_id.endswith("-checkbox") and getattr(component, "label", None) == IMAGE_STITCH:
            COMPONENTS[IMAGE_STITCH] = component
        for tab in ("txt2img", "img2img"):
            if elem_id == STITCH_GALLERY.format(tab=tab) and IMAGE_STITCH in COMPONENTS:
                # the switch is made right before its gallery
                COMPONENTS[f"{tab}_h3_stitch"] = COMPONENTS.pop(IMAGE_STITCH)
                COMPONENTS["stitch_tab"] = tab
        if elem_id in ("txt2img_batch_size", "img2img_batch_size"):
            key = elem_id.replace("batch_size", "h3_duration")
            if key not in COMPONENTS:
                COMPONENTS[key] = start_hidden(gr.Markdown(value="", visible=False, elem_id=key))
        if elem_id in ("setting_sd_model_checkpoint", "setting_sd_modules", "forge_ui_preset"):
            bind_all(elem_id)


def start_hidden(component):
    """Forge's Gradio 6 port turns visible=False into "hidden" for anything with an elem_id, and a "hidden" component
    updated before its tab is first opened (hide on load, show for the checkpoint) stays hidden. On Gradio 4 nothing changes."""
    component.visible = False
    return component


class Panel(MediaFields):
    def __init__(self, is_img2img):
        self.tab = "img2img" if is_img2img else "txt2img"
        self.is_img2img = is_img2img
        self.saved = gr.State({"active": False})
        # how many pictures ImageStitch's gallery holds, and whether the Last frame has one (COUNT_PICTURES). The group keeps
        # them out of the top-level form that Tabs Extension takes for the Script dropdown's (issue #17)
        with gr.Group(visible=False):
            self.pictures = gr.Number(value=0, precision=0, visible=False)
            self.has_last = gr.Number(value=0, precision=0, visible=False)
        with gr.Accordion("MiniMax H3", open=False, visible=False, elem_id=f"{self.tab}_h3_panel") as self.accordion:
            start_hidden(self.accordion)
            # what the inputs make with the selected checkpoint, and how long it is (describe)
            self.mode = gr.Markdown("", elem_id=f"{self.tab}_h3_mode")
            self.output = gr.Radio(["Video", "Still image"], value="Video", label="Output", elem_id=f"{self.tab}_h3_output")
            self.audio = gr.Checkbox(value=True, label="Include generated audio", elem_id=f"{self.tab}_h3_audio")
            self.better_sound = gr.Checkbox(value=False, label="Better sound with speed LoRAs",
                                            info="A speed LoRA or the pi-H3 adapter can make the sound metallic. With "
                                                 "this on, H3 redoes the sound without the LoRAs after the clip is made, "
                                                 "while it watches the clip, so the words stay on the lips. The picture "
                                                 "does not change; it takes a little longer.",
                                            elem_id=f"{self.tab}_h3_better_sound")
            self.sound_fields()
            if is_img2img:
                gr.Markdown("With an FL2VA checkpoint the input image is the **first frame**; for a **last frame** too, use "
                            "the field below or one image in the **ImageStitch Integrated** gallery; both follow "
                            "**Resize mode**. With a **Ref2VA** checkpoint the input "
                            "image is `<Picture 1>` and the gallery holds the next reference pictures, up to 9 in all. "
                            "**Still image** edits with any H3 checkpoint: the input image is `<Picture 1>` and the "
                            "gallery holds the next pictures. With the **P-H3-Image** text encoder and VAE, H3 makes "
                            "Still images only, the same way. Denoising strength is not used.")
            else:
                gr.Markdown("With an FL2VA checkpoint, the **last frame** goes in the field below, or as one image in the "
                            "**ImageStitch Integrated** gallery (img2img gives the first). With a **Ref2VA** checkpoint the gallery holds up to 9 "
                            "reference pictures, `<Picture 1>`, `<Picture 2>`... in order.")
            # video with an FL2VA checkpoint only
            with gr.Column(visible=False, elem_id=f"{self.tab}_h3_frames") as self.frames:
                start_hidden(self.frames)
                self.last_frame = gr.Image(type="pil", sources=["upload", "clipboard"], label="Last frame", height=240,
                                           elem_id=f"{self.tab}_h3_last_frame")
                self.instruction = gr.Checkbox(value=True, label="Add MiniMax's frame instruction to the prompt",
                                               info="With a first or last frame, the model reads the line it was trained "
                                                    "with, which says where each picture sits in the clip, before your "
                                                    "prompt. Your prompt stays as you wrote it, and a line already in "
                                                    "it is not repeated.",
                                               elem_id=f"{self.tab}_h3_frame_instruction")
            # MiniMax-H3-Image only: a black <Picture 1> for part of the denoising (blank_reference.py, aoleg's fork)
            with gr.Accordion("Blank reference (experimental)", open=False, visible=False,
                              elem_id=f"{self.tab}_h3_blank_reference") as self.blank_accordion:
                start_hidden(self.blank_accordion)
                gr.Markdown("Gives MiniMax-H3-Image a black picture as if for an edit, without editing anything: denser "
                            "colour and less pixel-level grit at 16 MP. **From** and **to** are percentages of the "
                            "denoising: each sixth is one of the model's six steps, so 33 starts at the third and keeps "
                            "the composition of the plain prompt; 0 changes the composition as another seed would. Not "
                            "used in an edit, which has its own pictures.")
                self.blank = gr.Checkbox(value=False, label="Blank reference", elem_id=f"{self.tab}_h3_blank")
                with gr.Row():
                    self.blank_from = gr.Slider(minimum=0, maximum=100, step=1, value=blank_reference.DEFAULT_START,
                                                label="Blank reference from (% of denoising)",
                                                elem_id=f"{self.tab}_h3_blank_from")
                    self.blank_to = gr.Slider(minimum=0, maximum=100, step=1, value=blank_reference.DEFAULT_END,
                                              label="Blank reference to (% of denoising)", elem_id=f"{self.tab}_h3_blank_to")
            # Ref2VA only: the H3 panel's own video and audio inputs, as ImageStitch Integrated takes pictures only
            with gr.Accordion("Reference video and audio", open=False, visible=False,
                              elem_id=f"{self.tab}_h3_reference_media") as self.reference_media:
                start_hidden(self.reference_media)
                gr.Markdown(f"Up to {MAX_REF_VIDEOS} videos and {MAX_REF_AUDIOS} audio clips, each at least 2 seconds, "
                            "15 seconds in all per kind: longer videos are cut to their first seconds, sound included. "
                            "Each kind is numbered in upload order: videos are `<Video 1>`, `<Video 2>`...; `<Audio j>` "
                            "counts the kept video soundtracks first, then the clips. A video longer than the clip keeps "
                            "its first part.")
                self.ref_media = gr.File(file_count="multiple", file_types=["video", "audio"],
                                         label="Reference videos and audio clips", elem_id=f"{self.tab}_h3_ref_media")
                self.keep_soundtrack = gr.Checkbox(value=True, label="Use each video's soundtrack",
                                                   elem_id=f"{self.tab}_h3_keep_soundtrack")
            # any H3 checkpoint (ui_media.py)
            self.guide_fields()
            self.control_fields()
            # after the generation, frame by frame with Forge's upscalers; the original video is kept
            with gr.Accordion("Upscale", open=False, elem_id=f"{self.tab}_h3_upscale"):
                gr.Markdown("Upscales the finished video frame by frame and saves it next to the original, with "
                            "`-upscaled` in its name. Not used for Still image.")
                with gr.Row():
                    self.upscaler = gr.Dropdown(choices=upscaler_names(), value=UPSCALE_OFF, label="Upscaler",
                                                elem_id=f"{self.tab}_h3_upscaler")
                    self.upscale_by = gr.Slider(minimum=1.0, maximum=MAX_UPSCALE, step=0.05, value=2.0,
                                                label="Upscale by", elem_id=f"{self.tab}_h3_upscale_by")
            self.status = gr.Markdown("Select the H3 text encoder, video VAE and audio VAE in VAE / Text Encoder.")
            with gr.Accordion("Components", open=False):
                self.summary = gr.Markdown("")
        self.bound = False
        self.attempts = []
        PANELS.append(self)

    @property
    def inputs(self):
        # the order integration.panel_media unpacks, then the Blank reference (integration.PANEL_BLANK), the last
        # frame (integration.PANEL_FRAMES) and Better sound (integration.PANEL_BETTER_SOUND)
        return [self.output, self.audio, self.audio_shift, self.ref_media, self.keep_soundtrack, *self.media_inputs,
                self.soundtrack, self.upscaler, self.upscale_by,
                self.blank, self.blank_from, self.blank_to, self.last_frame, self.instruction, self.better_sound]

    @property
    def frame_infotext_fields(self):
        """The frame instruction box, from the infotext of a generation with a first or last frame."""
        return [(self.instruction, frame_line.pasted)]

    @property
    def infotext_fields(self):
        """"H3 Blank reference: 33-100%" ticks the box and sets the sliders, "off" unticks it, and an infotext without
        the entry (older pictures, other models) leaves them as they are: None makes Forge skip the field (aoleg's
        fork, 0.18.3)."""
        def state(d):
            return blank_reference.pasted(d.get(blank_reference.INFOTEXT))

        def enabled(d):
            pasted = state(d)
            return None if pasted is None else pasted[0]

        def bound(d, index):
            pasted = state(d)
            return None if pasted is None or pasted[1] is None else (pasted[1].start, pasted[1].end)[index]

        def better_sound(d):
            # recorded only when it ran; an infotext without it leaves the box as it is
            return True if str(d.get(BETTER_SOUND_INFOTEXT, "")).lower() == "on" else None
        return [(self.blank, enabled), (self.blank_from, lambda d: bound(d, 0)), (self.blank_to, lambda d: bound(d, 1)),
                (self.better_sound, better_sound)]

    @property
    def needed(self):
        ids = [f"{self.tab}_{name}" for name in NATIVE_CONTROLS]
        return ids + ["setting_sd_model_checkpoint", "setting_sd_modules", f"{self.tab}_h3_duration"]

    def describe(self, saved, output, frames, stitch, pictures, last_frame, ref_media, guide_video, guide_audio,
                 control_video, control_mask, *_pictures):
        """The line at the top of the panel, and the Last frame shown only where it applies."""
        saved = saved or {}
        if not saved.get("active"):
            return "", gr.update()
        if saved.get("variant") in STILL_VARIANTS:
            output = "Still image"
        mode = saved.get("mode", "fl2va")
        pictures = pictures if stitch else 0
        video = output == "Video" and mode == "fl2va"
        text = mode_text(output, frames, self.is_img2img, mode, pictures, last_frame, len(ref_media or ()),
                         guide=bool(guide_video or guide_audio), control=bool(control_video), inpaint=bool(control_mask))
        note = f"  \n{BOTH_LAST_FRAMES}" if video and last_frame and pictures else ""
        return f"**Mode:** {text}{note}", gr.update(visible=video)

    def bind(self, trigger="?"):
        if self.bound:
            return
        if not _in_blocks():
            self.attempts.append(f"{trigger}: outside Blocks")
            return
        ids = [f"{self.tab}_{name}" for name in NATIVE_CONTROLS]
        needed = self.needed
        if any(name not in COMPONENTS for name in needed):
            self.attempts.append(f"{trigger}: waiting for {', '.join(n for n in needed if n not in COMPONENTS)}")
            logger.debug("Waiting for H3 native controls for %s.", self.tab)
            return
        native = [COMPONENTS[name] for name in ids]
        checkpoint = COMPONENTS["setting_sd_model_checkpoint"]
        modules = COMPONENTS["setting_sd_modules"]
        preset = COMPONENTS.get("forge_ui_preset")
        duration = COMPONENTS[f"{self.tab}_h3_duration"]
        defaults = [{key: getattr(c, key) for key in ("minimum", "maximum", "step", "label", "visible", "choices", "interactive")
                     if hasattr(c, key)} for c in native]
        preset_input = [preset] if preset is not None else []
        hidden_names = [name for name in HIDDEN_ACCORDIONS
                        if f"{self.tab}_{name}" in COMPONENTS and f"{self.tab}_{name}-checkbox" in COMPONENTS]
        hidden = [(COMPONENTS[f"{self.tab}_{name}"], COMPONENTS[f"{self.tab}_{name}-checkbox"]) for name in hidden_names]
        inputs = [checkpoint, self.output, modules, self.saved] + native + preset_input
        outputs = ([self.accordion, self.audio, self.audio_shift, self.soundtrack, duration, self.status, self.summary,
                    self.saved, self.reference_media] + native + preset_input
                   + [component for pair in hidden for component in pair] + [self.output, self.blank_accordion,
                                                                               self.better_sound])

        def update(value, output, module_values, saved, *values):
            preset_value = values[-1] if preset is not None else None
            values = values[:len(native)]
            info = checkpoint_info(value)
            error = ""
            active = False
            if info:
                try:
                    item = inspect_model(info.filename)
                    active = item is not None and item.role == "dit"
                except H3Error as exc:
                    error = str(exc)
            saved = dict(saved or {"active": False})
            entering = active and not saved.get("active")
            leaving = not active and saved.get("active")
            if entering:
                saved["native_preset"] = preset_value
                saved["native"] = [dict(config, value=value) for config, value in zip(defaults, values)]
                if preset_value is not None:
                    # the UI Preset dropdown holds the preset's name with Forge Neo's preset registry, its arch before
                    from .native.presets import preset_fps
                    saved["native"][0].update(preset_frame_view(preset_fps(preset_value), values[0]))
            summary = ""
            ref2va = False
            variant = None
            if active:
                try:
                    from .integration import module_paths
                    from .models import resolve_components
                    components = resolve_components(info.filename, module_paths(module_values))
                    variant = components.variant
                    ref2va = components.mode == "ref2va"
                    saved["mode"] = components.mode
                    mode = ("**Checkpoint type:** Ref2VA, reference pictures" if components.mode == "ref2va"
                            else "**Checkpoint type:** FL2VA, first and last frame")
                    if variant in STILL_VARIANTS:
                        ref2va = False
                        name = "P-H3-Image" if variant == PH3_IMAGE else "MiniMax-H3-Image"
                        mode = f"**Checkpoint type:** {name}, still images from text or edited from pictures"
                    summary = "  \n".join([mode] + [f"**{ROLE_LABELS[m.role].title()}:** {html.escape(m.path.name)} ({m.quantization})"
                                                    for m in components.models])
                    error = ""
                except H3Error as exc:
                    error = str(exc)
            # the variant the selected files make; while they cannot be resolved, the last one stays
            previous = saved.get("variant")
            current = (variant or previous or H3) if active else None
            still_only = current in STILL_VARIANTS
            # the image models make still images only
            if still_only:
                output = "Still image"
            updates = [gr.update() for _ in native]
            frames = values[0]
            if active:
                frames = DEFAULT_FRAMES if entering else frames
                updates[0] = gr.update(**frame_view(True, output, frames))
                frames = frame_view(True, output, frames)["value"]
                updates[1] = gr.update(value=1, visible=False)
                # the preset's sampler, schedule and CFG on entering H3, and when the files switch between H3 and
                # P-H3-Image (Forge's own preset switch brings its settings itself)
                if entering or (variant is not None and previous is not None and variant != previous):
                    sampler, scheduler, cfg = preset_settings(self.tab, VARIANT_PRESETS[current])
                    updates[2] = gr.update(value=sampler)
                    updates[3] = gr.update(value=scheduler)
                    updates[4] = gr.update(value=cfg) if cfg is not None else gr.update()
            elif leaving:
                native_snapshot = saved.pop("native", None)
                snapshot_preset = saved.pop("native_preset", preset_value)
                if native_snapshot:
                    switched = snapshot_preset != preset_value
                    own = None
                    if preset_value is not None:
                        from .native.presets import (
                            entered_from_another,
                            preset_fps,
                            preset_sampling,
                            shows_preset,
                        )
                        # two quick preset switches: the snapshot was taken when the dropdown already showed the second
                        switched = (switched or shows_preset(preset_value, self.is_img2img, values)
                                    or entered_from_another(preset_value, self.is_img2img,
                                                            [c["value"] for c in native_snapshot], is_h3_checkpoint))
                        own = preset_sampling(preset_value, self.is_img2img) if switched else None
                    if not switched:
                        updates = [gr.update(**config) for config in native_snapshot]
                    else:
                        # leaving through another UI preset: Forge's preset switch has already applied that preset's
                        # Batch Size / Frames, sampler, schedule and CFG (issue #18). It leaves alone what H3 hides:
                        # Batch Count, at 1, and the Frames slider for a still image
                        updates[0] = gr.update(visible=native_snapshot[0].get("visible", True))
                        updates[1] = gr.update(**native_snapshot[1])
                        if own is not None:
                            # and again here, since what H3 set on entering may have reached the screen after it
                            updates[0] = gr.update(**preset_frame_view(preset_fps(preset_value), own.batch_size))
                            updates[2] = gr.update(value=own.sampler)
                            updates[3] = gr.update(value=own.scheduler)
                            # 0 is a preset without its own CFG: Forge leaves the one on screen, which was H3's
                            updates[4] = gr.update(value=own.cfg if own.cfg > 0 else native_snapshot[4]["value"])
            saved["active"] = active
            if current is None:
                saved.pop("variant", None)
            else:
                saved["variant"] = current
            if still_only:
                output_update = gr.update(value="Still image", interactive=False)
            elif previous in STILL_VARIANTS:
                output_update = gr.update(interactive=True)
            else:
                output_update = gr.update()
            if error:
                status = html.escape(error)
            elif still_only:
                status = STILL_STATUS[current]
            elif output == "Video":
                status = "H3 generates audio jointly. This checkbox controls audio in the exported video."
            else:
                status = ("Still image renders a single frame; in img2img the input image and the gallery are pictures "
                          "to edit.")
            return [gr.update(visible=active), gr.update(visible=active and output == "Video"),
                    gr.update(visible=active and output == "Video"), gr.update(visible=active and output == "Video"),
                    gr.update(value=f"{frames} frames / {FPS} FPS = {frames / FPS:.2f} seconds" if active else "",
                              visible=active and output == "Video"), status, summary, saved,
                    gr.update(visible=active and ref2va)] + updates + (
                                  [gr.update()] if preset is not None else []) + hidden_updates(
                                  hidden_names, active, leaving, DETAIL_ACCORDIONS if still_only else ()) + [
                                  output_update, gr.update(visible=active and current == H3_IMAGE),
                                  gr.update(visible=active and output == "Video" and not still_only)]

        switch, gallery = COMPONENTS.get(f"{self.tab}_h3_stitch"), COMPONENTS.get(STITCH_GALLERY.format(tab=self.tab))
        facts = [self.saved, self.output, native[0], switch if switch is not None else gr.State(False), self.pictures,
                 self.has_last, self.ref_media, self.guide_video, self.guide_audio, self.control_video, self.control_mask,
                 gallery if gallery is not None else gr.State(None), self.last_frame]
        described = dict(fn=self.describe, inputs=facts, outputs=[self.mode, self.frames], js=COUNT_PICTURES, queue=False,
                         show_progress=False)
        for event in (checkpoint.change, self.output.change, modules.change):
            event(update, inputs=inputs, outputs=outputs, queue=False, show_progress=False).then(**described)
        if switch is not None and gallery is not None:
            gallery.upload(**described)
            for component in (switch, gallery, COMPONENTS.get(f"{self.tab}_{STITCH_UPLOAD}")):
                if component is not None:
                    component.change(**described)
            for name in STITCH_REMOVE:
                button = COMPONENTS.get(f"{self.tab}_{name}")
                if button is not None:
                    quiet = dict(queue=False, show_progress=False)
                    button.click(lambda: None, **quiet).then(lambda: time.sleep(REMOVE_WAIT), **quiet).then(**described)
        for component in (native[0], self.last_frame, self.ref_media, self.guide_video, self.guide_audio,
                          self.control_video, self.control_mask):
            component.change(**described)
        # Frame changes update duration without overwriting any other native controls.
        native[0].change(lambda n, output: gr.update(value=f"{int(n)} frames / {FPS} FPS = {int(n) / FPS:.2f} seconds"),
                         inputs=[native[0], self.output], outputs=[duration], queue=False, show_progress=False)
        gr.context.Context.root_block.load(update, inputs=inputs, outputs=outputs, queue=False,
                                           show_progress=False).then(**described)
        self.bound = True
        logger.info("H3 native controls connected for %s.", self.tab)


def preset_settings(tab, preset=H3_PRESET):
    """The sampler, schedule and CFG of the h3 (ph3, h3i) arch's UI preset, which start from the reference workflows'
    (every Forge sampler and schedule works): with Forge Neo's preset registry those of the selected preset when it is
    of that arch, else of the arch's own preset, as the Preset Editor keeps them (native/presets.py preset_name);
    before it, the ones saved for the preset in Settings. A CFG of 0 keeps the current one (None), as Forge's presets
    do."""
    kind = "i2i" if tab == "img2img" else "t2i"
    try:
        from .native.presets import preset_name, preset_values
        values = preset_values(kind, preset_name(preset))
    except (ImportError, AttributeError):
        values = {}
    default_sampler, default_scheduler = PRESET_DEFAULTS[preset]
    sampler = values.get("sampler") or default_sampler
    scheduler = values.get("scheduler") or default_scheduler
    cfg = values.get("cfg")
    if cfg is None:
        cfg = 1.0
    return sampler, scheduler, cfg if cfg > 0 else None


def hidden_updates(names, active, leaving, shown=()):
    """For each hidden accordion: the accordion, then its checkbox (the value Forge reads). The ones in `shown` stay
    visible with their value while H3 is active (Hires. fix with the image models, for Regenerate 2K Detail)."""
    updates = []
    for name in names:
        if active and name in shown:
            updates += [gr.update(visible=True), gr.update()]
        elif active:
            updates += [gr.update(visible=False), gr.update(value=False)]
        elif leaving:
            updates += [gr.update(visible=True), gr.update()]
        else:
            updates += [gr.update(), gr.update()]
    return updates


def bind_all(trigger="ui_tabs"):
    for panel in PANELS:
        panel.bind(trigger)
    return []


def check_bindings(*_args):
    # Forge also builds panel instances it never renders; a tab is fine as long as one of its panels is bound
    for tab in dict.fromkeys(panel.tab for panel in PANELS):
        panels = [panel for panel in PANELS if panel.tab == tab]
        if any(panel.bound for panel in panels):
            continue
        missing = sorted({name for panel in panels for name in panel.needed if name not in COMPONENTS})
        attempts = [attempt for panel in panels for attempt in panel.attempts]
        logger.error("H3 native controls were not found for %s (missing: %s; attempts: %s); restart Forge after "
                     "updating it.", tab, ", ".join(missing) or "none", "; ".join(attempts) or "none")


def reset():
    COMPONENTS.clear()
    PANELS.clear()
