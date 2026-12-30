"""H3 inside Forge's own txt2img flow, through script callbacks.

Forge loads the model (native/patches.py registers it), samples and decodes as usual. The callbacks here turn the
Frames control into H3's length, give the sampler the packed video+audio noise, and write the MP4 with sound.
"""

import json
from fractions import Fraction
from pathlib import Path

from . import blank_reference, detail, frame_line, keyframes, references
from . import upscale as upscale_module
from .contracts import (
    AUDIO_SHIFT,
    FPS,
    GENERATED_SOUNDTRACK,
    H3_IMAGE,
    MIN_FRAMES,
    PH3_IMAGE,
    PH3_SHIFT,
    STILL_VARIANTS,
    VARIANT_LABELS,
    GenerationRequest,
    H3Error,
    max_references,
    set_pending_error,
)
from .media import export_video, find_ffmpeg
from .models import image_grid, inspect_model, resolve_components

# StableDiffusionProcessing.distilled_cfg_scale when a request does not set it
API_DEFAULT_DISTILLED_CFG = 3.5
# where the panel's Blank reference box and its from / to sliders sit in the script's arguments (ui.Panel.inputs),
# after Output, audio, Audio shift and the 22 media inputs panel_media takes
PANEL_BLANK = slice(25, 28)
# then its Last frame and the frame instruction box
PANEL_FRAMES = slice(28, 30)
# then the Better sound box (native/better_sound.py)
PANEL_BETTER_SOUND = 30
# img2img Resize mode "Just resize (latent upscale)": it would interpolate the placeholder latent
LATENT_UPSCALE = 3


def checkpoint_info(value):
    # the same lookup Forge applies to a checkpoint override: alias, then title substring, with or without the hash
    from modules import sd_models
    return sd_models.get_closet_checkpoint_match(value)


def select_h3(p):
    """The selected checkpoint when it is an H3 diffusion model; read from its header, before Forge loads it."""
    from modules import shared
    overrides = getattr(p, "override_settings", {})
    info = checkpoint_info(overrides.get("sd_model_checkpoint", shared.opts.sd_model_checkpoint))
    if info is None:
        return None
    item = inspect_model(info.filename)
    return info if item is not None and item.role == "dit" else None


def module_paths(values):
    from modules_forge import main_entry
    result = []
    for value in values or []:
        # Forge Neo keys its list by file name; with "Show filenames without folder" off the dropdown sends the path
        # under models/VAE or models/text_encoder, which Forge itself reduces to the file name (modules_change)
        path = main_entry.module_list.get(value) or main_entry.module_list.get(Path(value).name, value)
        if not Path(path).is_file():
            raise H3Error(f"Selected H3 component is unavailable: {Path(value).name}. Refresh the model list.")
        result.append(str(Path(path).resolve()))
    return result


def validate_processing(p):
    if getattr(p, "n_iter", 1) != 1:
        raise H3Error("H3 makes one video per run: set Batch Count to 1. Frames sets the length.")
    if getattr(p, "restore_faces", False):
        raise H3Error("Disable Restore faces for H3 generation.")
    if getattr(p, "image_mask", None) is not None:
        raise H3Error("H3 does not inpaint: remove the mask and use the plain img2img image input.")
    if (getattr(p, "subseed_strength", 0) > 0 or getattr(p, "seed_resize_from_w", -1) > 0
            or getattr(p, "seed_resize_from_h", -1) > 0):
        raise H3Error("Disable variation seed and seed resize for H3.")


def script_selected(p) -> bool:
    """A script from Forge's Script dropdown (X/Y/Z plot, Prompts from file...): its index comes first."""
    return bool(getattr(p, "script_args", ())) and p.script_args[0] not in (0, None, "None")


JSON_SETTING = "h3_save_json"
OUTPUT_SCALE_SETTING = "h3_output_scale"
# the setting's choices and the fraction of each side of a still that is kept
OUTPUT_SCALES = {"1": Fraction(1), "3/4": Fraction(3, 4), "2/3": Fraction(2, 3), "1/2": Fraction(1, 2),
                 "1/4": Fraction(1, 4)}


def output_scale() -> tuple[str, Fraction]:
    """The [H3] Output scale setting (aoleg's fork, 0.13.1): its label and the fraction of each side of a decoded still
    that is kept."""
    from modules import shared
    label = str(getattr(shared.opts, OUTPUT_SCALE_SETTING, "1"))
    return (label, OUTPUT_SCALES[label]) if label in OUTPUT_SCALES else ("1", Fraction(1))


SMALL_SIZE_SETTING = "h3_image_small_size"
# what MiniMax-H3-Image does with a size below 4 MP (h3_image.MIN_RECOMMENDED_PIXELS): Wan2GP's 4 MP canvas, shrunk
# back afterwards, or the size as asked
SMALL_SIZE_CANVAS = "Generate at 4 MP and scale down to the requested size"
SMALL_SIZE_AS_ASKED = "Generate at the requested size"
SMALL_SIZES = (SMALL_SIZE_CANVAS, SMALL_SIZE_AS_ASKED)
GENERATION_SIZE_INFOTEXT = "H3 Generation size"


def small_size_choice() -> str:
    """The [H3] MiniMax-H3-Image below 4 MP setting; the 4 MP canvas when it is unset or unknown."""
    from modules import shared
    value = getattr(shared.opts, SMALL_SIZE_SETTING, SMALL_SIZE_CANVAS)
    return value if value in SMALL_SIZES else SMALL_SIZE_CANVAS


def generation_sizes(p, request) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """(output, canvas, first) as (width, height): the size Forge returns (twice Width and Height with Regenerate 2K
    Detail), the size it is generated at, and the size of the first pass (half the canvas with Regenerate 2K Detail,
    else the canvas itself). MiniMax-H3-Image below 4 MP is generated on a 4 MP canvas of the same proportions when
    Settings says so; with Regenerate 2K Detail its sides are multiples of 64, so the first pass stays on the 32 grid."""
    from .native import h3_image
    plan = getattr(p, "h3_detail", None)
    output = (plan.width, plan.height) if plan is not None else (request.width, request.height)
    canvas = output
    if request.variant == H3_IMAGE and small_size_choice() == SMALL_SIZE_CANVAS:
        multiple = h3_image.CANVAS_MULTIPLE * (detail.SCALE if plan is not None else 1)
        canvas = h3_image.canvas_size(*output, multiple=multiple)
    first = (canvas[0] // detail.SCALE, canvas[1] // detail.SCALE) if plan is not None else canvas
    return output, canvas, first


def lora_folders() -> list[str]:
    """Forge's LoRA folders (models/Lora and any --lora-dirs)."""
    from modules import shared
    options = shared.cmd_opts
    return [folder for folder in [getattr(options, "lora_dir", None), *(getattr(options, "lora_dirs", None) or [])]
            if folder]


def detail_plan(p, variant):
    """Hires. fix on a txt2img request: the Regenerate 2K Detail plan (detail.py), with the LoRA and the latent
    upscaler found first; an H3Error says what to change. None with Hires. fix off."""
    from modules import shared
    plan = detail.plan(p, variant, tuple(getattr(shared, "latent_upscale_modes", None) or ()),
                       bool(getattr(shared.opts, "use_old_hires_fix_width_height", False)))
    if plan is None:
        return None
    lora = detail.find_lora(lora_folders())
    if lora is None:
        raise detail.missing_lora()
    p.h3_detail_files = (lora, detail.upscaler_path())
    if not getattr(p, "hr_second_pass_steps", 0):
        p.hr_second_pass_steps = plan.steps
    if getattr(p, "hr_sampler_name", None) in (None, "", "Use same sampler"):
        # Wan2GP's phase 2 runs Euler whatever phase 1 used (H3_PHASE_2_SAMPLE_SOLVER)
        p.hr_sampler_name = detail.PHASE_2_SAMPLER
    for line in detail.notes(p, plan, variant):
        print(f"[MiniMax H3] {line}")
    return plan


CONTROL_DEFAULTS = {"strength": 1.0, "start": 0.0, "end": 1.0}
# the second control's preprocessor choice that leaves it out
CONTROL2_OFF = "Off"


def panel_media(values) -> dict:
    """The H3 panel's media inputs after Output, audio and Audio shift, as before_process takes them: the reference
    files (videos and audio clips together), the soundtrack checkbox, then the guide video, its soundtrack checkbox,
    the guide audio and the guide frame, then the Control: model, video, preprocessor, mask, source video, strength,
    start and end, then the second control's video, preprocessor, strength, start and end, then the MP4's soundtrack,
    then the Upscaler and Upscale by of the finished video.
    An API call may send fewer; the rest keep their defaults."""
    (files, keep, guide_video, guide_soundtrack, guide_audio, guide_frame,
     control_model, control_video, preprocessor, mask, source, strength, start, end,
     video2, preprocessor2, strength2, start2, end2, soundtrack, upscaler, upscale_by) = (list(values) + [None] * 22)[:22]
    guide = None
    if guide_video or guide_audio:
        guide = {"video": guide_video, "audio": guide_audio, "frame": 0 if guide_frame is None else guide_frame,
                 "soundtrack": guide_soundtrack is not False}
    control = None
    if control_model or control_video or mask:
        values = {"strength": strength, "start": start, "end": end}
        control = {"model": control_model, "video": control_video, "preprocessor": preprocessor, "mask": mask,
                   "source": source, **{k: CONTROL_DEFAULTS[k] if v is None else v for k, v in values.items()}}
    control2 = None
    if preprocessor2 and preprocessor2 != CONTROL2_OFF:
        values = {"strength": strength2, "start": start2, "end": end2}
        control2 = {"video": video2, "preprocessor": preprocessor2,
                    **{k: CONTROL_DEFAULTS[k] if v is None else v for k, v in values.items()}}
    if isinstance(files, str):
        files = [files]
    return {"ref_media": list(files or ()), "keep_soundtrack": keep is not False, "guide": guide, "control": control,
            "control2": control2, "soundtrack": soundtrack or GENERATED_SOUNDTRACK,
            "upscale": upscale_module.settings(upscaler, upscale_by)}


def panel_frames(values) -> dict:
    """The panel's Last frame and frame instruction box, from all the script's arguments; an API call that sends fewer
    has neither."""
    last_frame, instruction = (list(values[PANEL_FRAMES]) + [None] * 2)[:2]
    return {"last_frame": last_frame, "frame_instruction": bool(instruction)}


def panel_better_sound(values) -> bool:
    """The panel's Better sound box, from all the script's arguments; off for an API call that does not send it."""
    return len(values) > PANEL_BETTER_SOUND and bool(values[PANEL_BETTER_SOUND])


def control_model_path(value):
    """A Fun ControlNet chosen by file name (the panel's list) or given as a path (an API call)."""
    if not value:
        return None
    if Path(value).is_file():
        return str(Path(value).resolve())
    path = control_models().get(value)
    if path is None:
        raise H3Error(f"Fun ControlNet {value} was not found. Put it in models/ControlNet and refresh the list.")
    return path


def control_folders():
    from modules import paths_internal
    from modules_forge import shared as forge_shared
    folders = [forge_shared.controlnet_dir, *getattr(forge_shared.cmd_opts, "controlnet_dirs", [])]
    # ComfyUI's folder for model patches, in case models are shared with it
    folders.append(str(Path(paths_internal.models_path) / "model_patches"))
    try:
        # reForge: --model-patches-dir and its setting
        from modules_forge import role_loader
        folders += role_loader.role_roots("model_patch")
    except ImportError:
        pass
    return list(dict.fromkeys(str(folder) for folder in folders if folder))


def control_models():
    from . import control
    return control.list_models(control_folders())


def run_preprocessor(name, resolution):
    """The frame function of a Forge Neo preprocessor; the legacy ones keep their model between frames (they unload
    it after every call otherwise), see finish_preprocessor."""
    from modules_forge.shared import supported_preprocessors
    preprocessor = supported_preprocessors.get(name)
    if preprocessor is None:
        raise H3Error(f"Forge has no {name} preprocessor; check that its built-in ControlNet extensions are enabled.")
    sliders = [slider_default(slider) for slider in (preprocessor.slider_1, preprocessor.slider_2, preprocessor.slider_3)]
    unload = getattr(preprocessor, "unload_function", None)
    if unload is not None:
        preprocessor.unload_function = None
        _unloads.append((preprocessor, unload))

    def run(frame):
        try:
            return preprocessor(frame, resolution, *sliders)
        except Exception as e:
            raise H3Error(f"The {name} preprocessor failed: {type(e).__name__}: {e}") from e

    return run


def slider_default(slider):
    """A preprocessor slider's default value, as the ControlNet panel would send it; None when it is hidden."""
    settings = getattr(slider, "gradio_update_kwargs", None) or {}
    return settings.get("value") if settings.get("visible") else None


_unloads = []


def finish_preprocessor():
    while _unloads:
        preprocessor, unload = _unloads.pop()
        preprocessor.unload_function = unload
        try:
            unload()
        except Exception as e:
            print(f"[MiniMax H3] could not unload the {preprocessor.name} preprocessor: {e}")


def control_summary(controls):
    texts = []
    for control in controls:
        parts = [kind for kind, used in (("control video", control.frames is not None),
                                         ("inpainting mask", control.mask is not None)) if used]
        by = f" ({control.preprocessor})" if control.preprocessor else ""
        texts.append(f"{' and '.join(parts)}{by}, strength {control.strength:g}")
    return f"Fun ControlNet {Path(controls[0].model).name}: {'; '.join(texts)}"


def control_infotext(controls):
    params = {"H3 Control model": Path(controls[0].model).stem}
    for n, control in enumerate(controls):
        prefix = "H3 Control" if n == 0 else f"H3 Control {n + 1}"
        params[f"{prefix} strength"] = control.strength
        if control.preprocessor:
            params[f"{prefix} preprocessor"] = control.preprocessor
        if (control.start, control.end) != (0.0, 1.0):
            params[f"{prefix} range"] = f"{control.start:g}-{control.end:g}"
        if control.mask is not None:
            params[f"{prefix} inpainting"] = True
    return params


def collect_control(settings, width, height, frames, ffmpeg=""):
    from modules import shared

    from . import control
    if not settings:
        return None
    try:
        return control.collect(control_model_path(settings["model"]), settings["video"], settings["preprocessor"],
                               settings["mask"], settings["source"], settings["strength"], settings["start"],
                               settings["end"], width, height, frames, ffmpeg,
                               run_preprocessor=lambda name: run_preprocessor(name, min(width, height)),
                               cancelled=lambda: shared.state.interrupted)
    finally:
        finish_preprocessor()


def before_process(p, output, include_audio, audio_shift=AUDIO_SHIFT, ref_audios=(), ref_videos=(), keep_soundtrack=True,
                   guide=None, ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                   last_frame=None, frame_instruction=False, better_sound=False):
    """Before Forge loads the model: check the request and turn Frames into a single H3 generation."""
    p.h3_request = None
    p.h3_better_sound = bool(better_sound)
    set_pending_error(None)
    try:
        _before_process(p, output, include_audio, audio_shift, ref_audios, ref_videos, keep_soundtrack, guide, ref_media,
                        control, control2, soundtrack, upscale, last_frame, frame_instruction)
    except H3Error as error:
        set_pending_error(error)
        raise


def script_before_process(p, output, include_audio, audio_shift=AUDIO_SHIFT, *media):
    """before_process as Forge's script runner calls it: a rejected request prints one line instead of the traceback
    Forge logs for any exception; the error stays pending and stops the generation when the model is first called."""
    values = (output, include_audio, audio_shift, *media)
    try:
        before_process(p, output, include_audio, audio_shift, **panel_media(media), **panel_frames(values),
                       better_sound=panel_better_sound(values))
    except H3Error as error:
        print(f"[MiniMax H3] {error}")


def _drop_refiner(p):
    """Forge's Refiner swaps another checkpoint in partway through sampling, which an H3 generation cannot take. The
    panel hides and clears it when an H3 checkpoint is chosen, but a value left on by another preset (Wan) can still
    arrive here; Forge only reads it after this, so H3 runs without it."""
    if getattr(p, "refiner_checkpoint", None) not in (None, "", "None", "none"):
        print("[MiniMax H3] The Refiner does not apply to H3; this generation runs without it.")
    p.refiner_checkpoint = None
    p.refiner_switch_at = None


def validate_img2img(p, mode="fl2va"):
    if not getattr(p, "init_images", None):
        role = "<Picture 1>, the first reference" if mode == "ref2va" else "the first frame"
        raise H3Error(f"Add an input image for H3 in img2img: it becomes {role}.")
    if getattr(p, "resize_mode", 0) == LATENT_UPSCALE:
        raise H3Error("H3 does not take the latent upscale resize mode. Choose another Resize mode.")


def _before_process(p, output, include_audio, audio_shift, ref_audios=(), ref_videos=(), keep_soundtrack=True, guide=None,
                    ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                    last_frame=None, frame_instruction=False):
    p.h3_controls = []
    p.h3_soundtrack = None
    p.h3_upscale = None
    p.h3_last_frame = None
    p.h3_frame_instruction = False
    p.h3_references = []
    p.h3_reference_audios = []
    p.h3_reference_videos = []
    p.h3_reference_images = []
    p.h3_guide = None
    p.h3_detail = p.h3_detail_files = p.h3_draft = None
    info = select_h3(p)
    if info is None:
        return
    p.h3_checkpoint = info.filename
    _drop_refiner(p)
    from modules import processing, shared
    is_img2img = isinstance(p, processing.StableDiffusionProcessingImg2Img)
    validate_processing(p)
    if control2 and not control:
        raise H3Error("The second H3 control uses the Fun ControlNet of the first: select it under Control.")
    overrides = getattr(p, "override_settings", {})
    components = resolve_components(info.filename, module_paths(overrides.get("forge_additional_modules", shared.opts.forge_additional_modules)))
    mode = components.mode
    still = output == "Still image"
    variant = components.variant
    image_model = variant in STILL_VARIANTS
    limit = max_references(variant)
    if image_model:
        # the image models make stills from text, or edit <Picture 1> with the other pictures as references
        name = VARIANT_LABELS[variant]
        if not still:
            # as the panel does: an API call that leaves the H3 arguments out sends the default Output, Video
            print(f"[MiniMax H3] {name} makes still images only: rendering a Still image")
            output, still = "Still image", True
        if any(ref_audios or ()) or any(ref_videos or ()) or any(ref_media or ()):
            raise H3Error(f"{name} takes pictures only: remove the reference audio and videos.")
        mode = "fl2va"
    elif getattr(p, "enable_hr", False) or getattr(p, "txt2img_upscale", False):
        raise H3Error("Disable Hires. fix for MiniMax H3: Hires. fix runs Regenerate 2K Detail with the image models "
                      "(P-H3-Image, MiniMax-H3-Image) only.")
    if not still and script_selected(p):
        # each script run is a plain Forge generation that passes the checks above (aoleg's fork, 0.12.2); with video
        # the MP4 and its soundtrack are written per run, a combination not validated yet
        raise H3Error("Forge's scripts (X/Y/Z plot, Prompts from file...) work with H3 still images. "
                      "For video, select Script: None.")
    if still and mode == "fl2va" and (is_img2img or references.collect(p, is_img2img, limit)):
        # editing a still conditions on the pictures as references, with any H3 checkpoint (ComfyUI's
        # MiniMaxH3ReferenceToVideo in Fizgig H3 Still's edit workflow); audio and video references stay Ref2VA's
        if ref_audios or ref_videos or any(ref_media or ()):
            raise H3Error("Reference audio and videos need a Ref2VA checkpoint.")
        mode = "ref2va"
    if is_img2img:
        validate_img2img(p, mode)
        keyframes.settle_preserved_aspect(p)
    p.h3_fast = components.dit.variant == "fast"
    p.h3_experimental = components.experimental
    if components.experimental:
        print(f"[MiniMax H3] {VARIANT_LABELS[variant]} with the {components.experimental} (experimental: it was not "
              "released with this text encoder)")
    if p.h3_fast:
        # its recipe: 8 steps, video shift 10 (audio 3), and the VSA sparse attention it was trained with
        print("[MiniMax H3] FastH3 checkpoint: use 8 steps and Shift 10; turn on Sparse Attention Integrated for its VSA attention")
    chosen = keyframes.panel_picture(last_frame)
    if chosen is not None and (still or mode == "ref2va"):
        # hidden in the panel then, but the field keeps its picture
        print("[MiniMax H3] the panel's Last frame is for video with an FL2VA checkpoint; this generation runs without it")
    last, refs, audios, videos = None, [], [], []
    ffmpeg = getattr(shared.opts, "h3_ffmpeg_path", "")
    # the panel's single file list, told apart by FFmpeg, then any files an API call names by kind
    media_videos, media_audios = references.split_media(ref_media, ffmpeg)
    ref_audios = media_audios + [path for path in ref_audios or () if path]
    ref_videos = media_videos + [path for path in ref_videos or () if path]
    if mode == "ref2va" and variant == H3_IMAGE:
        # MiniMax-H3-Image encodes each picture with its short edge between 1024 and 2048, whatever the image's size
        from .native import h3_image
        refs = [h3_image.reference_picture(image) for image in references.collect(p, is_img2img, limit)]
    elif mode == "ref2va":
        # the original pictures (img2img input first), each scaled to the clip's area on its own; P-H3-Image keeps
        # them to scale them again for the larger pass of Regenerate 2K Detail
        images = references.collect(p, is_img2img, limit)
        refs = [references.prepare(image, p.width, p.height) for image in images]
        p.h3_reference_images = images if variant == PH3_IMAGE else []
    else:
        last = keyframes.last_frame(p, p.width, p.height, None if still else chosen)
    request = GenerationRequest(width=p.width, height=p.height, frames=p.batch_size, output=output, include_audio=include_audio,
                                first_frame=is_img2img and mode == "fl2va", last_frame=last is not None,
                                audio_shift=audio_shift, mode=mode, references=len(refs),
                                reference_audios=len(ref_audios), reference_videos=len(ref_videos),
                                guide_frame=guide["frame"] if guide else None, control=bool(control),
                                variant=variant)
    if mode == "ref2va":
        # decoded only once the request is valid; a reference video keeps at most the clip's own length
        audios = references.collect_audios(ref_audios, ffmpeg)
        # a still is one frame, but a reference video still needs the shortest grid length
        videos = references.collect_videos(ref_videos, max(request.frames, MIN_FRAMES), bool(keep_soundtrack), ffmpeg)
    if guide:
        p.h3_guide = references.collect_guide(request.guide_index, request.frames, p.width, p.height, guide["video"],
                                              guide["audio"], guide["soundtrack"], ffmpeg)
    if control:
        p.h3_controls = [collect_control(control, p.width, p.height, request.frames, ffmpeg)]
        if control2:
            # the same Fun ControlNet with another condition; the video above unless it has its own, no inpainting
            second = {**control2, "model": control["model"], "video": control2["video"] or control["video"],
                      "mask": None, "source": None}
            p.h3_controls.append(collect_control(second, p.width, p.height, request.frames, ffmpeg))
        if getattr(p, "cfg_scale", 1.0) != 1.0:
            print(f"[MiniMax H3] the Fun ControlNet is guidance-distilled: use CFG 1 (CFG {p.cfg_scale:g} applies guidance twice)")
    if request.output == "Video" and soundtrack not in (None, "", GENERATED_SOUNDTRACK):
        if request.include_audio:
            # with inpainting only, the video being redrawn
            control_video = (control["video"] or control["source"]) if control else None
            p.h3_soundtrack = references.source_soundtrack(soundtrack, p.h3_guide, control_video,
                                                           ref_videos if mode == "ref2va" else (), ffmpeg)
        else:
            print(f"[MiniMax H3] Soundtrack {soundtrack} is not used: the video is written without audio")
    if request.output == "Video":
        find_ffmpeg(ffmpeg)
        if upscale:
            upscale_module.find(upscale["upscaler"])
            p.h3_upscale = upscale
    p.h3_soundtrack_choice = soundtrack if p.h3_soundtrack is not None else None
    if image_model and not is_img2img:
        p.h3_detail = detail_plan(p, variant)
    p.h3_request = request
    p.h3_last_frame = last
    # an API request has its prompt sent as it is: its caller writes the line, or leaves it out
    p.h3_frame_instruction = bool(frame_instruction) and request.keyframes and not getattr(p, "is_api", False)
    p.h3_references = refs
    p.h3_reference_audios = audios
    p.h3_reference_videos = videos
    p.batch_size = 1
    if is_img2img:
        # H3 generates the whole clip from noise; the input image conditions it as the first frame or <Picture 1>
        p.denoising_strength = 1.0
    audio = "with audio" if request.include_audio else "without audio"
    frames = " and ".join(name for name, used in (("first", request.first_frame), ("last", request.last_frame)) if used)
    conditioning = f", {frames} frame" if frames else ""
    if request.mode == "ref2va":
        parts = [f"{n} reference {kind}{'s' if n != 1 else ''}" for n, kind in
                 ((request.references, "picture"), (request.reference_videos, "video"),
                  (request.reference_audios, "audio clip")) if n or kind == "picture"]
        conditioning = ", Ref2VA with " + ", ".join(parts)
    if p.h3_guide is not None:
        kinds = " and ".join(kind for kind, used in (("frames", p.h3_guide.frames is not None),
                                                      ("audio", p.h3_guide.audio is not None)) if used)
        conditioning += f", guide {kinds} at frame {request.guide_index}"
    if p.h3_controls:
        conditioning += ", " + control_summary(p.h3_controls)
    if p.h3_soundtrack is not None:
        conditioning += f", soundtrack from the {soundtrack.lower()}"
    length = "" if still else f"{request.frames} frames at "
    if image_model:
        audio = VARIANT_LABELS[variant]
    print(f"[MiniMax H3] {request.output.lower()}: {length}{request.width}x{request.height}, {audio}{conditioning}")


def blank_window(request, enabled, start, end):
    """The panel's Blank reference as a blank_reference.Window for this generation, or None: MiniMax-H3-Image text to
    image only. An edit has its own pictures, and the other variants size or present a picture otherwise (P-H3-Image
    takes an edit's pictures at the generated size, so a blank one would double every step's sequence)."""
    window = blank_reference.window(enabled, start, end)
    if window is None:
        return None
    if request.variant != H3_IMAGE:
        print(f"[MiniMax H3] Blank reference is for MiniMax-H3-Image; it is off for {VARIANT_LABELS[request.variant]}")
        return None
    if request.mode == "ref2va":
        print("[MiniMax H3] Blank reference is off for an edit: its pictures are the references")
        return None
    return window


def process(p, blank=False, blank_from=blank_reference.DEFAULT_START, blank_to=blank_reference.DEFAULT_END):
    """blank, blank_from, blank_to: the panel's Blank reference box and its from / to sliders (percent of the
    denoising), PANEL_BLANK of the script's arguments; an API call without them gets the defaults (off)."""
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    if not getattr(p.sd_model, "is_h3", False):
        raise H3Error("Forge did not load the H3 model. Check the VAE / Text Encoder selection and the console.")
    from .native import lora_keys

    # Forge loads this generation's LoRAs after the scripts' process(): diffusers-named ones (Wan2GP's pDMD) need the
    # H3 names in its key map, and its LoRA module may have been imported after the extension
    lora_keys.install()
    engine = p.sd_model
    last = getattr(p, "h3_last_frame", None)
    refs = getattr(p, "h3_references", [])
    audios = getattr(p, "h3_reference_audios", [])
    videos = getattr(p, "h3_reference_videos", [])
    window = blank_window(request, blank, blank_from, blank_to)
    # Forge caches the conditioning by prompt, which knows nothing of the pictures, videos and audio labels before it
    if (request.keyframes or refs or audios or videos or window is not None or engine.condition_images()
            or getattr(engine, "reference_audios", None) or getattr(engine, "reference_videos", None)):
        p.clear_prompt_cache()
    if window is not None:
        # a black <Picture 1>, sized as MiniMax-H3-Image's edit sizes any picture (blank_reference.py)
        from .native import h3_image
        engine.set_references([h3_image.reference_picture(blank_reference.blank_picture())])
        p.extra_generation_params[blank_reference.INFOTEXT] = window.label()
    elif request.mode == "ref2va":
        engine.set_references(refs, audios, videos)
    else:
        engine.set_keyframes(keyframes.to_tensor(last) if last is not None else None)
    if window is None and request.variant == H3_IMAGE and request.mode != "ref2va":
        # recorded off too, so pasting this picture's infotext unticks a box ticked by default (ui-config.json)
        p.extra_generation_params[blank_reference.INFOTEXT] = blank_reference.OFF
    engine.set_blank_window(window)
    guide = getattr(p, "h3_guide", None)
    engine.set_guide(guide)
    controls = getattr(p, "h3_controls", [])
    engine.set_control(controls)
    if controls:
        p.extra_generation_params.update(control_infotext(controls))
    if getattr(p, "h3_soundtrack", None) is not None:
        p.extra_generation_params["H3 Soundtrack"] = p.h3_soundtrack_choice
    engine.set_audio_shift(request.audio_shift)
    # [H3] Output scale shrinks stills only; a video keeps its size
    scale_label, scale = output_scale() if request.frames == 1 else ("1", Fraction(1))
    engine.set_output_scale(scale)
    if scale < 1:
        p.extra_generation_params["H3 Output scale"] = scale_label
    from .native import lcm
    if getattr(p, "sampler_name", None) == lcm.SAMPLER:
        # recorded under the settings' infotext names when they are not the defaults, so pasting sets them back
        first, last = lcm.noise_settings()
        if (first, last) != (lcm.S_NOISE_START, lcm.S_NOISE_END):
            p.extra_generation_params[lcm.S_NOISE_START_INFOTEXT] = f"{first:g}"
            p.extra_generation_params[lcm.S_NOISE_END_INFOTEXT] = f"{last:g}"
    p.extra_generation_params.update({"H3 Variant": "FastH3"} if getattr(p, "h3_fast", False) else {})
    if request.variant == PH3_IMAGE:
        _use_ph3_sampling(p)
    elif request.variant == H3_IMAGE:
        _use_h3_image_sampling(p, engine)
    if getattr(p, "h3_experimental", ""):
        # a pairing the models were not released with (models.Components.experimental), with any variant
        p.extra_generation_params["H3 Experimental"] = p.h3_experimental
    p.extra_generation_params.update({"H3 Mode": "Ref2VA"} if request.mode == "ref2va" else {})
    p.extra_generation_params.update({"H3 References": request.references} if request.references else {})
    p.extra_generation_params.update({"H3 Reference videos": request.reference_videos} if request.reference_videos else {})
    p.extra_generation_params.update({"H3 Guide frame": request.guide_index} if guide is not None else {})
    p.extra_generation_params.update({"H3 Reference audios": request.reference_audios} if request.reference_audios else {})
    p.extra_generation_params.update({"H3 First frame": True} if request.first_frame else {})
    p.extra_generation_params.update({"H3 Last frame": True} if request.last_frame else {})
    _set_frame_instruction(p, engine, request)

    from .native.presets import PRESET, SHIFT, preset_arch, preset_values
    if request.variant in STILL_VARIANTS:
        # Forge hands this to the engine's set_shift; the image models keep both flow shifts at 1
        p.distilled_cfg_scale = PH3_SHIFT
    elif preset_arch() != PRESET:
        # outside a preset of the h3 arch the slider is another model's Distilled CFG; keep H3's own shift (and
        # infotext). The selected preset is a name with Forge Neo's preset registry ("MiniMax H3", or a user's own)
        p.distilled_cfg_scale = SHIFT
    elif getattr(p, "is_api", False) and p.distilled_cfg_scale == API_DEFAULT_DISTILLED_CFG:
        # an API request that leaves distilled_cfg_scale out gets Forge's Flux default; use the preset's Shift
        shift = preset_values("t2i").get("shift")
        p.distilled_cfg_scale = SHIFT if shift is None else shift
    p.extra_generation_params.update({"H3 Frames": request.frames, "H3 FPS": FPS,
                                      "H3 Audio": request.include_audio, "H3 Output": request.output})
    if request.audio_shift != AUDIO_SHIFT and request.variant not in STILL_VARIANTS:
        p.extra_generation_params["H3 Audio shift"] = request.audio_shift
    if getattr(p, "h3_upscale", None):
        p.extra_generation_params.update({"H3 Upscaler": p.h3_upscale["upscaler"], "H3 Upscale by": p.h3_upscale["scale"]})
    plan = getattr(p, "h3_detail", None)
    if plan is not None:
        # Forge records the Hires. fix fields themselves (Hires upscale, steps, Denoising strength...)
        p.extra_generation_params[detail.INFOTEXT] = plan.label()
    if request.variant == H3_IMAGE:
        _, canvas, first = generation_sizes(p, request)
        size = f"{canvas[0]}x{canvas[1]}"
        p.extra_generation_params[GENERATION_SIZE_INFOTEXT] = size if plan is None else f"{first[0]}x{first[1]}, {size}"


def _set_frame_instruction(p, engine, request):
    """With a first or last frame and the panel's box on, the engine puts MiniMax's instruction line in front of the
    prompt it encodes (frame_line.py); the prompt itself stays as written, in the infotext too."""
    added = bool(getattr(p, "h3_frame_instruction", False))
    engine.set_frame_instruction(added, request.frames)
    if not request.keyframes:
        return
    p.extra_generation_params[frame_line.INFOTEXT] = frame_line.ON if added else frame_line.OFF
    if added:
        prompts = getattr(p, "all_prompts", None)
        prompt = prompts[0] if prompts else p.prompt
        line = frame_line.line(prompt, request.first_frame, request.last_frame, request.frames)
        print(f"[MiniMax H3] frame instruction added before the prompt: {line}" if line else
              "[MiniMax H3] the prompt already has the frame instruction")


def _use_ph3_sampling(p):
    """P-H3-Image samples on its checkpoint's own sigma grid (8 steps; another count reads the same curve), whatever the
    Schedule type, as ComfyUI's ManualSigmas does in its workflows."""
    from .native import ph3
    p.sampler_noise_scheduler_override = ph3.sigmas
    p.extra_generation_params["H3 Variant"] = "P-H3-Image"
    p.extra_generation_params["H3 Sigmas"] = "P-H3-Image grid"
    advice = []
    if getattr(p, "steps", ph3.STEPS) != ph3.STEPS:
        advice.append(f"{ph3.STEPS} steps")
    if getattr(p, "sampler_name", "Euler") != "Euler":
        advice.append("the Euler sampler")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1")
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] P-H3-Image samples on its own sigma grid with both shifts at 1 (Schedule type is not used){note}")


def _use_h3_image_sampling(p, engine):
    """MiniMax-H3-Image samples with no shift, and its PDD heads follow the sigma grid they were distilled on (from the
    checkpoint's metadata, MiniMax's published one when the file has none), whatever the schedule.

    Every sampler and Schedule type runs as Forge runs it. Forge's own schedules read the sigma table, which follows
    the grid (native/sampling.py), as ComfyUI's MiniMaxH3ImageModelSampling does: Simple at 6 steps is MiniMax's
    reference recipe. Its last step, at sigma 0.232, leaves speckle with Euler and Heun (aoleg's same-seed tests in #8),
    and not with the H3-Image LCM sampler (native/lcm.py), which noises each clean estimate afresh: the h3i default. The
    H3-Image schedules (native/schedules.py) end the last model evaluation at sigma 0.42, for Euler and Heun."""
    from .native import h3_image, schedules
    path = getattr(p, "h3_checkpoint", None)
    grid = (image_grid(path) if path else None) or h3_image.PDD_SIGMAS
    engine.set_image_grid(grid)
    scheduler = getattr(p, "scheduler", None)
    schedule = schedules.find(scheduler)
    p.extra_generation_params["H3 Variant"] = "MiniMax-H3-Image"
    advice = []
    if schedule is None and getattr(p, "sampler_name", "") in ("Euler", "Heun"):
        advice.append(f"the H3-Image LCM sampler on this schedule, or an H3-Image schedule with {p.sampler_name} "
                      f"({scheduler} follows the checkpoint's own grid, whose last sigma leaves speckle with "
                      f"{p.sampler_name})")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1 (it is distilled without guidance)")
    name = schedule[1] if schedule is not None else scheduler
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] MiniMax-H3-Image samples on the {name} schedule with no shift{note}")
    output, canvas, _ = generation_sizes(p, p.h3_request)
    if canvas != output:
        print(f"[MiniMax H3] {output[0]}x{output[1]} is below 4 MP: generating at {canvas[0]}x{canvas[1]} and scaling "
              "down with an exact area filter (Settings > MiniMax H3)")
    else:
        size = h3_image.size_advice(*output)
        if size:
            print(f"[MiniMax H3] {size}")


def before_sampling(p, noise):
    import torch

    from .native import patches
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    from modules import rng
    if request.first_frame and p.sd_model.first_frame is None:
        error = H3Error("The img2img input image did not reach H3. Set Settings > VAE > VAE for Encoding to Full, "
                        "and check the console for an earlier error.")
        set_pending_error(error)
        raise error
    engine = p.sd_model
    plan = getattr(p, "h3_detail", None)
    # Regenerate 2K Detail: Forge's hires pass is the detail pass, the first pass composes at half the size
    detail_pass = plan is not None and bool(getattr(p, "is_hr_pass", False))
    output, canvas, first = generation_sizes(p, request)
    width, height = canvas if detail_pass else first
    # the size Forge expects back from this pass
    expected = output if plan is None or detail_pass else (request.width, request.height)
    draft = _upscaled_draft(p, width, height) if detail_pass else None
    if detail_pass:
        _detail_references(p, request, width, height)
    engine.set_output_size(None if (width, height) == expected else expected)
    shape = engine.prepare(request.frames, width, height, int(p.seeds[0]))
    if detail_pass:
        _start_detail_pass(p, plan, draft)
    elif plan is not None:
        _keep_draft(p)
    _set_sparse_attention(p)
    _add_control(p)
    if request.output == "Still image":
        _reserve_still(p)
    else:
        _reserve_references(p)
        _reserve_low_rank(p)
    _use_pdmd(p, request)
    _use_pi_h3(p, request)
    _use_better_sound(p, request)
    _note_pdd(p)
    # Forge made p.rng for an image latent; the samplers that add noise on the way (ancestral, SDE, res_multistep)
    # draw from it too, so it has to give the packed shape
    p.rng = rng.ImageRNG(shape, p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength,
                         seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)
    if request.mode == "ref2va" and request.output == "Still image":
        # an edit: its noise must not be the one its picture grew from (native/edit_noise.py)
        from .native import edit_noise
        key = edit_noise.pictures_key(getattr(p, "h3_references", None))
        if key:
            p.rng = edit_noise.ShuffledRNG(p.rng, key, engine.generation.shapes.video)
    p.modified_noise = p.rng.next().to(device=noise.device, dtype=noise.dtype)
    if getattr(p, "init_latent", None) is not None:
        # img2img samples from init_latent at full denoise; the packed start is pure noise
        p.init_latent = torch.zeros_like(p.modified_noise)
    patches.begin_sampling()


PDMD_SAMPLERS = ("Euler", "LCM", "H3-Image LCM")


def _use_pdmd(p, request):
    """Wan2GP's pDMD LoRA on MiniMax-H3-Image or P-H3-Image (native/pdmd.py): away from the model's native step count
    (6 and 8) the steps follow the schedule the LoRA is trained on, flow shift 12 whatever the Schedule type, as
    Wan2GP samples it; on MiniMax-H3-Image each step weighs the output heads by the share of their interval it
    covers. Known only now: Forge loads the LoRAs after the scripts' process()."""
    from .native import pdmd
    engine = p.sd_model
    measure = getattr(engine, "pdmd_strength", None)
    if request.variant not in STILL_VARIANTS or measure is None:
        return
    strength = measure()
    if strength <= 0.0:
        return
    if request.variant == H3_IMAGE:
        engine.generation.head_overlap = True
    steps = int(getattr(p, "steps", 0) or 0)
    native = pdmd.NATIVE_STEPS[request.variant]
    label = VARIANT_LABELS[request.variant]
    if steps == native:
        p.extra_generation_params[pdmd.INFOTEXT] = "native schedule"
        print(f"[MiniMax H3] pDMD LoRA at {native} steps: {label} keeps its own schedule (2 or 4 steps use the LoRA's)")
        return
    p.sampler_noise_scheduler_override = pdmd.sigmas
    p.extra_generation_params[pdmd.INFOTEXT] = f"flow shift {pdmd.SHIFT:g}"
    p.extra_generation_params["H3 Sigmas"] = "pDMD"
    advice = []
    if strength != 1.0:
        advice.append("LoRA weight 1")
    if getattr(p, "sampler_name", "Euler") not in PDMD_SAMPLERS:
        # Wan2GP offers Euler (its profiles' default) and an LCM that noises each step afresh
        advice.append("the Euler or an LCM sampler")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1")
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] pDMD LoRA: {label} samples {steps} steps on the LoRA's schedule, flow shift {pdmd.SHIFT:g} "
          f"(Schedule type is not used){note}")


PI_H3_SAMPLERS = ("Euler",)


def _use_pi_h3(p, request):
    """Lakonik's pi-H3 adapter (native/pi_h3.py): its own schedule in 2 or 4 steps, whatever the Schedule type, and
    both flow shifts at 12 / 3, whatever the Shift slider and the Audio shift. Known only now: Forge loads the LoRAs
    after the scripts' process()."""
    from .native import pi_h3
    engine = p.sd_model
    if request.variant in STILL_VARIANTS:
        return
    strength = pi_h3.strength(engine.forge_objects.unet)
    if strength <= 0.0:
        return
    engine.set_flow_shifts(pi_h3.SHIFT_VIDEO, pi_h3.SHIFT_AUDIO)
    p.sampler_noise_scheduler_override = pi_h3.sigmas
    steps = int(getattr(p, "steps", 0) or 0)
    p.extra_generation_params[pi_h3.INFOTEXT] = f"flow shift {pi_h3.SHIFT_VIDEO:g} / {pi_h3.SHIFT_AUDIO:g}"
    p.extra_generation_params["H3 Sigmas"] = "pi-H3"
    advice = []
    if steps not in pi_h3.STEPS:
        advice.append("2 or 4 steps (the adapter's own count)")
    if strength != 1.0:
        advice.append("weight 1")
    if getattr(p, "sampler_name", "Euler") not in PI_H3_SAMPLERS:
        advice.append("the Euler sampler")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1")
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] pi-H3 adapter: {steps} steps on its own schedule, flow shift {pi_h3.SHIFT_VIDEO:g} for the "
          f"video and {pi_h3.SHIFT_AUDIO:g} for the audio (Schedule type, Shift and Audio shift are not used){note}")


def _has_loras(unet) -> bool:
    return bool(getattr(unet, "patches", None)) or any((getattr(unet, "weight_wrapper_patches", None) or {}).values())


def _use_better_sound(p, request):
    """The panel's Better sound box (native/better_sound.py): the engine redoes the clip's audio without the LoRAs when
    there is audio to redo and something to leave out."""
    from .native import better_sound
    engine = p.sd_model
    engine.better_sound = False
    if not getattr(p, "h3_better_sound", False):
        return
    reason = None
    if request.variant in STILL_VARIANTS or request.frames == 1:
        reason = "a still image has no sound"
    elif not request.include_audio:
        reason = "Include generated audio is off"
    elif getattr(p, "h3_soundtrack", None) is not None:
        reason = "the video keeps a source's own sound"
    elif getattr(p, "h3_fast", False):
        reason = "FastH3 is distilled itself, there is no normal H3 to redo the sound with"
    elif not _has_loras(engine.forge_objects.unet):
        reason = "no LoRA is applied, so the sound already comes from the normal H3"
    if reason:
        print(f"[MiniMax H3] Better sound is not used: {reason}")
        return
    engine.better_sound = True
    p.extra_generation_params[better_sound.INFOTEXT] = "on"
    print(f"[MiniMax H3] Better sound: after decoding, H3 redoes the audio without the LoRAs in {better_sound.STEPS} "
          "small steps, watching the clip")


def _keep_draft(p):
    """The first pass of Regenerate 2K Detail: its sampler's result is kept for the detail pass, which Forge only hands a
    resized copy of it (a Latent upscale of the packed latent, meaningless for H3)."""
    sampler = getattr(p, "sampler", None)
    if sampler is None:
        return
    original = sampler.sample

    def sample(*args, **kwargs):
        sampler.sample = original
        samples = original(*args, **kwargs)
        p.h3_draft = samples.detach()
        return samples

    sampler.sample = sample


def _upscaled_draft(p, width, height):
    """The first pass's video latent doubled by the latent upscaler, with its audio rows (empty, or a still's two)."""
    generation = getattr(p.sd_model, "generation", None)
    draft = getattr(p, "h3_draft", None)
    if draft is None or generation is None:
        raise H3Error("Regenerate 2K Detail: the first pass's latent did not reach the detail pass. Check the console "
                      "for an earlier error.")
    video, audio = generation.shapes.unpack(draft[:1].float().cpu())
    _, upscaler = p.h3_detail_files
    return detail.upscale_latent(video, height // 16, width // 16, upscaler), audio


def _detail_references(p, request, width, height):
    """P-H3-Image encodes an edit's pictures at the generated area: the detail pass takes them at its own, as Wan2GP's
    phase 2 does. MiniMax-H3-Image sizes them whatever the output, and a text-to-image request has none."""
    images = getattr(p, "h3_reference_images", None)
    if request.mode != "ref2va" or not images:
        return
    p.sd_model.set_references([references.prepare(image, width, height) for image in images])


def _start_detail_pass(p, plan, draft):
    """The detail pass on Forge's hires pass: the Regenerate 2K LoRA on this pass's UNet, the detail sigmas in place of
    the schedule, and the upscaled latent in place of the one Forge resized."""
    engine = p.sd_model
    video, audio = draft
    packed = engine.generation.shapes.pack(video, audio.to(video.dtype))
    lora, _ = p.h3_detail_files
    detail.apply_lora(engine, lora)
    p.sampler_noise_scheduler_override = detail.schedule(plan)
    sampler = p.sampler
    original = sampler.sample_img2img

    def sample_img2img(p_, x, noise, *args, **kwargs):
        sampler.sample_img2img = original
        return original(p_, packed.to(device=noise.device, dtype=noise.dtype), noise, *args, **kwargs)

    sampler.sample_img2img = sample_img2img
    print(f"[MiniMax H3] Regenerate 2K Detail pass: {plan.width}x{plan.height}, sigmas "
          f"{', '.join(f'{s:.4g}' for s in plan.sigmas)}")


def _note_pdd(p):
    """An Acc LoRA (alibaba-pai's PDD, Kijai's ComfyUI conversion) brings a bank of output heads, one per stretch of
    the schedule; each step blends the heads it spans for one Euler step, so other samplers mix its velocities."""
    heads = p.sd_model.pdd_heads()
    if heads == 1:
        return
    p.extra_generation_params["H3 PDD heads"] = heads
    if p.sampler_name != "Euler":
        print(f"[MiniMax H3] Acc (PDD) LoRA with {heads} heads: it is made for the Euler sampler and its step count "
              f"(8 for the Acc 8-Step LoRAs); {p.sampler_name} mixes its velocities")


def _add_control(p):
    """Forge loads the Fun ControlNet next to the DiT for sampling, as its own ControlNet extension does: an extra
    model patcher on this generation's copy of the UNet patcher, with VRAM kept free for the control stream."""
    engine = p.sd_model
    controls = getattr(engine.generation, "controls", None)
    if not controls:
        return
    unet = engine.forge_objects.unet.clone()
    unet.add_extra_model_patcher_during_sampling(engine.control_model[1])
    shapes = engine.generation.shapes
    tokens = shapes.video_size // 24 // 4 + shapes.audio[-1] * 2
    # the hidden state the streams start from, then each control stream and one block output of it, in the DiT's
    # 16-bit compute dtype
    states = 1 + 2 * len(controls)
    unet.add_extra_preserved_memory_during_sampling(states * tokens * unet.model.diffusion_model.hidden_size * 2)
    engine.forge_objects.unet = unet


def _reserve_references(p):
    """Forge sizes the sampling memory from the packed latent alone, but Ref2VA's reference pictures, videos and their
    audio join the DiT sequence too: a 15 s reference video at 768x1344 doubles it (session 11 ran out of memory in the
    MLP). Their latents are reserved with Forge's own estimate, on this generation's copy of the UNet patcher."""
    engine = p.sd_model
    refs = getattr(engine.generation, "refs", None) or []
    elements = sum(ref[key].numel() for ref in refs for key in ("latent", "audio_latent") if ref.get(key) is not None)
    if not elements:
        return
    from modules import shared
    unet = engine.forge_objects.unet.clone()
    batch = 2 if getattr(shared, "batch_cond_uncond", True) else 1
    unet.add_extra_preserved_memory_during_sampling(int(unet.model.memory_required([batch, 1, elements])))
    engine.forge_objects.unet = unet


def _reserve_low_rank(p):
    """LoRAs on H3's quantized layers run on the fly as a low-rank term beside the quantized matmul (native/lora.py),
    whose update Forge does not count: a turbo LoRA's on mlp.fc1 ran a 48 GB card out of memory at 1344x768, 124 frames.
    The update goes in pieces of a fixed size, which is reserved here with Forge's own estimate."""
    from .native import lora
    engine = p.sd_model
    reserved = lora.reserve_bytes(engine.forge_objects.unet)
    if not reserved:
        return
    unet = engine.forge_objects.unet.clone()
    unet.add_extra_preserved_memory_during_sampling(reserved)
    engine.forge_objects.unet = unet


def _reserve_still(p):
    """A still's packed latent is a single frame, from which Forge reserves too little: next to a resident text encoder
    P-H3-Image ran out of VRAM and crashed the video driver (#8). The DiT's whole sequence, the image, the references
    and the prompt, is reserved per token instead (ported from aoleg's fork), so the text encoder leaves VRAM when the
    two do not fit together."""
    from .native.engine import still_sampling_memory, still_sampling_tokens
    engine = p.sd_model
    reserved = still_sampling_memory(engine.generation)
    unet = engine.forge_objects.unet.clone()
    unet.add_extra_preserved_memory_during_sampling(reserved)
    engine.forge_objects.unet = unet
    print(f"[MiniMax H3] keeping {reserved / 2**30:.1f} GiB of VRAM free for sampling "
          f"({still_sampling_tokens(engine.generation)} tokens at most)")


def _set_sparse_attention(p):
    """With Sparse Attention Integrated on, H3 runs its own version of it: the conditioning and generated-audio rows
    stay exact, and FastH3 uses the VSA tiling it was trained with (native/sparse.py)."""
    from .native import sparse
    settings = sparse.script_settings(p)
    if settings is None:
        return
    vsa = getattr(p, "h3_fast", False)
    predictor = p.sd_model.forge_objects.unet.model.predictor
    p.sd_model.generation.sparse = sparse.from_settings(settings, predictor.percent_to_sigma, vsa=vsa)
    mode = "VSA, as FastH3 was trained" if vsa else "text, picture and audio rows exact"
    print(f"[MiniMax H3] Sparse Attention Integrated: H3 sparse attention ({mode})")


def after_sampling(p):
    from .native import patches
    if getattr(p, "h3_request", None) is not None:
        patches.end_sampling()


def video_target(p, seed):
    """Where Forge Neo saves its own videos, named as it names its images: the Videos output folder (or the single
    Output Directory, when Settings sets one), the image subfolder pattern when images are saved into subfolders, and
    the <counter>-<filename pattern> name, so the newest clip sorts last."""
    from modules import images, shared
    opts = shared.opts
    folder = Path(getattr(opts, "outdir_samples", "") or getattr(opts, "outdir_videos", "") or "outputs/videos")
    prompts = getattr(p, "prompts", None)
    namegen = images.FilenameGenerator(p, seed, prompts[0] if prompts else p.prompt, image=None)
    to_dirs = getattr(opts, "save_to_dirs", False)
    if to_dirs:
        subfolder = namegen.apply(getattr(opts, "directories_filename_pattern", "") or "[prompt_words]")
        subfolder = subfolder.lstrip(" ").rstrip("\\ /")
        if subfolder:
            folder = folder / subfolder
    folder.mkdir(parents=True, exist_ok=True)
    pattern = (getattr(p, "override_settings", None) or {}).get("samples_filename_pattern")
    if pattern is None:
        pattern = getattr(opts, "samples_filename_pattern", "") or ("[seed]" if to_dirs else "[seed]-[prompt_spaces]")
    decoration = namegen.apply(pattern)
    numbered = getattr(opts, "save_images_add_number", True) or decoration == ""
    first = images.get_next_sequence_number(str(folder), "") if numbered else 0
    for n in range(500):
        if numbered:
            name = f"{first + n:05}-{decoration}" if decoration else f"{first + n:05}"
        else:
            # without the counter a name can repeat: a second clip gets a suffix instead of replacing the first
            name = decoration if n == 0 else f"{decoration}-{n}"
        target = folder / f"{name}.mp4"
        if not target.exists() and not target.with_suffix(".json").exists():
            return target.resolve()
    raise H3Error(f"No free file name for the H3 video in {folder}.")


def postprocess(p, processed):
    """After Forge's own outputs: write the MP4 with sound next to them."""
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    from .native import patches
    patches.end_sampling()
    p.h3_draft = None
    engine = p.sd_model
    generation = getattr(engine, "generation", None)
    from modules import shared
    try:
        if request.output != "Video" or generation is None or generation.frames is None:
            return
        if shared.state.interrupted or shared.state.skipped:
            processed.comments += "H3 video not written: the generation was interrupted\n"
            return
        _write_video(p, processed, request, generation)
    finally:
        engine.release_generation()


def _write_video(p, processed, request, generation):
    import torch
    from modules import shared

    # [T, H, W, 3] uint8, the form FFmpeg reads
    frames = generation.frames.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
    soundtrack = getattr(p, "h3_soundtrack", None)
    audio = (generation.waveform if soundtrack is None else soundtrack) if request.include_audio else None
    infotext = processed.infotexts[0] if processed.infotexts else processed.info
    target = video_target(p, generation.seed)
    output = export_video(frames, audio, target, ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""), infotext=infotext,
                          cancelled=lambda: shared.state.interrupted)
    sidecar = dict(prompt=p.prompt, negative_prompt=p.negative_prompt, seed=generation.seed, width=request.width,
                   height=request.height, frames=request.frames, fps=FPS, steps=p.steps, sampler=p.sampler_name,
                   scheduler=p.scheduler, cfg=p.cfg_scale, include_audio=audio is not None,
                   first_frame=request.first_frame, last_frame=request.last_frame, mode=request.mode,
                   references=request.references, infotext=infotext)
    if getattr(p, "h3_frame_instruction", False):
        sidecar["frame_instruction"] = frame_line.line(p.prompt, request.first_frame, request.last_frame, request.frames)
    if getattr(shared.opts, JSON_SETTING, True):
        try:
            Path(output).with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        except OSError as error:  # the video is saved, with its settings inside
            processed.comments += f"H3 settings not written next to the video: {error}\n"
    processed.video_path = output
    processed.comments += f"H3 video saved to {output}\n"
    chosen = getattr(p, "h3_upscale", None)
    if chosen:
        # the original stays; the upscaled copy is the result the UI shows
        upscale_module.free_vram()
        larger = export_video(frames, audio, Path(output).with_name(Path(output).stem + "-upscaled.mp4"),
                              ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""), infotext=infotext,
                              cancelled=lambda: shared.state.interrupted,
                              transform=upscale_module.frame_function(chosen))
        processed.video_path = larger
        processed.comments += f"H3 upscaled video saved to {larger}\n"
    for n, control in enumerate(getattr(p, "h3_controls", [])):
        if not control.preprocessor or control.frames is None:
            continue
        # what the preprocessor made of the video, to check it against the result
        suffix = "-control.mp4" if n == 0 else f"-control{n + 1}.mp4"
        guide = export_video(control.frames, None,
                             Path(output).with_name(Path(output).stem + suffix),
                             ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""), cancelled=lambda: shared.state.interrupted)
        processed.comments += f"H3 control video saved to {guide}\n"
