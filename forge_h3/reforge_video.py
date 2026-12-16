"""What reForge's own H3 video lacks, added around its generation (reforge.py): a guide anchored at any frame, a Fun
ControlNet that follows a video, with a mask and a second condition, the audio stream's own flow shift, and the original
sound of a source in the MP4.

reForge keeps the first and last frame, Ref2VA, the sampling, the decoding and the files: the guide joins the
conditioning it made, and the ControlNet runs through its own recipe, which takes a video and a mask though its
ControlNet unit sends one picture.
"""

import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from . import integration, references
from .contracts import AUDIO_SHIFT, GENERATED_SOUNDTRACK, SAMPLE_RATE, H3Error, integer
from .media import export_video

TAG = "[MiniMax H3]"
# how many arguments the panel's video fields take after the Blank reference's: Audio shift, Soundtrack, then the Guide's
# and the Control's (ui_media.MediaFields.media_inputs)
FIELDS = 19


@dataclass
class Clip:
    """The panel's part of the video being generated, read at the clip's size."""
    size: tuple[int, int, int]  # width, height and frames
    audio_shift: float = AUDIO_SHIFT
    guide: references.Guide | None = None
    controls: list = field(default_factory=list)  # control.ControlInput
    sound: object = None  # the MP4's sound when it is not H3's own, [2, samples] at 32 kHz
    soundtrack: str = GENERATED_SOUNDTRACK
    latents: dict = field(default_factory=dict)  # the guide's keyframe, by the size of the pass


_run = {"clip": None}


def settings(values) -> dict:
    """The video fields of the script's arguments; an API call may send fewer."""
    audio_shift, soundtrack, *media = (list(values) + [None] * FIELDS)[:FIELDS]
    # panel_media takes the reference files first, which reForge has fields for, and the soundtrack after the controls
    return {**integration.panel_media([None, None, *media, soundtrack]),
            "audio_shift": AUDIO_SHIFT if audio_shift is None else float(audio_shift)}


def asks(chosen) -> bool:
    """True when the panel asks for something that only a video takes."""
    return bool(chosen and (chosen["guide"] or chosen["control"] or chosen["control2"]
                            or chosen["soundtrack"] != GENERATED_SOUNDTRACK))


@contextmanager
def as_files(items):
    """Media files as paths: reForge keeps the Video tab's and the API's as bytes."""
    with tempfile.TemporaryDirectory(prefix="h3-", ignore_cleanup_errors=True) as folder:
        paths = []
        for n, item in enumerate(items or ()):
            if isinstance(item, bytes):
                path = os.path.join(folder, f"reference-{n + 1}")
                with open(path, "wb") as file:
                    file.write(item)
                item = path
            if item:
                paths.append(item)
        yield paths


def guide_index(frame, frames: int) -> int:
    """The guide's frame counted from the start; a negative one counts from the end."""
    frame = integer(frame, "Guide frame")
    index = frame if frame >= 0 else frames + frame
    if not 0 <= index < frames:
        raise H3Error(f"H3 Guide frame {frame} is outside the clip's {frames} frames (0 to {frames - 1}, or -1 to "
                      f"-{frames} from the end).")
    return index


def read_clip(p, chosen: dict, width: int, height: int, frames: int) -> Clip:
    from . import reforge

    ffmpeg = reforge._option("h3_ffmpeg_path", "") or ""
    clip = Clip((width, height, frames), chosen["audio_shift"], soundtrack=chosen["soundtrack"])
    guide, control, control2 = chosen["guide"], chosen["control"], chosen["control2"]
    if control2 and not control:
        raise H3Error("The second H3 control uses the Fun ControlNet of the first: select it under Control.")
    if guide:
        clip.guide = references.collect_guide(guide_index(guide["frame"], frames), frames, width, height, guide["video"],
                                              guide["audio"], guide["soundtrack"], ffmpeg)
        if clip.guide.audio is not None and getattr(p.sd_model.forge_objects, "audio_vae", None) is None:
            raise H3Error("The guide's sound needs H3's audio VAE: put it in models/VAE.")
    if control:
        clip.controls = [integration.collect_control(control, width, height, frames, ffmpeg)]
        if control2:
            # the same Fun ControlNet with another condition; the video above unless it has its own, no inpainting
            second = {**control2, "model": control["model"], "video": control2["video"] or control["video"],
                      "mask": None, "source": None}
            clip.controls.append(integration.collect_control(second, width, height, frames, ffmpeg))
    if clip.soundtrack != GENERATED_SOUNDTRACK:
        control_video = (control["video"] or control["source"]) if control else None
        with as_files((getattr(p, "reference_videos", None) or [])[:1]) as videos:
            clip.sound = references.source_soundtrack(clip.soundtrack, clip.guide, control_video, videos, ffmpeg)
    return clip


def note(p, clip: Clip) -> None:
    """The clip's entries in the infotext, under the names Forge Neo writes, and one line in the console."""
    params, said = p.extra_generation_params, []
    if clip.guide is not None:
        params["H3 Guide frame"] = clip.guide.index
        kinds = " and ".join(kind for kind, used in (("frames", clip.guide.frames is not None),
                                                      ("audio", clip.guide.audio is not None)) if used)
        said.append(f"guide {kinds} at frame {clip.guide.index}")
    if clip.controls:
        params.update(integration.control_infotext(clip.controls))
        said.append(integration.control_summary(clip.controls))
        if float(p.cfg_scale) != 1.0:
            print(f"{TAG} the Fun ControlNet is guidance-distilled: use CFG 1 (CFG {p.cfg_scale:g} applies guidance twice)")
    if clip.sound is not None:
        params["H3 Soundtrack"] = clip.soundtrack
        said.append(f"soundtrack from the {clip.soundtrack.lower()}")
    if clip.audio_shift != AUDIO_SHIFT:
        params["H3 Audio shift"] = clip.audio_shift
        said.append(f"audio shift {clip.audio_shift:g}")
    if said:
        print(f"{TAG} video: {', '.join(said)}")


def run_video(p, original):
    from modules_forge import native_pipeline

    from . import reforge

    chosen = reforge._panel["video"]
    if chosen is None or getattr(p, "init_latent", None) is not None:
        return original(p)
    size = native_pipeline.fit(p, p.sd_model.family)  # the sides and the length, rounded as reForge does
    clip = chosen.get("clip")  # the same files for every clip of a batch count
    if clip is None or clip.size != size:
        clip = chosen["clip"] = read_clip(p, chosen, *size)
    note(p, clip)
    _run["clip"] = clip
    try:
        out = original(p)
    finally:
        _run["clip"] = None
    replace_sound(p, clip)
    p.h3_controls = clip.controls  # media() writes them next to the result
    return out


# --- the guide -------------------------------------------------------------------------------------------------------


def guide_keyframe(objects, guide: references.Guide, width: int, height: int, frames: int) -> dict:
    """ComfyUI MiniMaxH3AddGuide: the guide's frames as one clip and its audio cut to what is left after its frame."""
    from comfy.ldm.minimax.model import FRAME_RESCALE
    from modules_forge import dynamic_vram, forge_memory
    from modules_forge.comfy_recipes import minimax_h3

    keyframe = {"resolved_frame_index": guide.index}
    try:
        if guide.frames is not None:
            pixels = torch.from_numpy(guide.frames.copy()).float().div(255.0)
            if pixels.shape[1:3] != (height, width):
                pixels = minimax_h3._resize(pixels, width, height, "center")
            with forge_memory.match_inference_mode(objects.vae):
                keyframe["latent"] = objects.vae.encode(pixels)
        if guide.audio is not None:
            room = math.floor(minimax_h3.temporal_shape(frames)[2] - FRAME_RESCALE * guide.index)
            if room < 1:
                raise H3Error(f"H3 Guide frame {guide.index} is past the end of the clip's audio.")
            sound = {"waveform": torch.from_numpy(guide.audio.copy()).float()[None], "sample_rate": SAMPLE_RATE}
            with forge_memory.match_inference_mode(objects.audio_vae):
                keyframe["audio_latent"] = minimax_h3._encode_ref_audio(objects.audio_vae, sound)[0][..., :room].clone()
    finally:
        dynamic_vram.after_stage()
    return keyframe


def conditioned(original):
    """native_pipeline.conditioned: the guide next to the first and last frame in the prompt's conditioning."""

    def wrapped(p, family, positive, negative, *args, **kwargs):
        positive, negative = original(p, family, positive, negative, *args, **kwargs)
        clip = _run["clip"]
        if clip is not None and clip.guide is not None:
            import node_helpers

            from . import reforge
            size = reforge.pass_size(p)
            if size not in clip.latents:
                clip.latents[size] = guide_keyframe(p.sd_model.forge_objects, clip.guide, *size, clip.size[2])
            positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": [clip.latents[size]]}, append=True)
        return positive, negative

    return wrapped


# --- the audio shift and the Fun ControlNet --------------------------------------------------------------------------


_control = {"path": None, "patch": None}


def control_patch(path: str):
    if _control["path"] != path:
        from modules_forge.comfy_recipes import model_patch
        _control.update(path=None, patch=None)  # the old one leaves the memory first
        _control.update(path=path, patch=model_patch.load_model_patch(path))
    return _control["patch"]


def _pixels(frames):
    return None if frames is None else torch.from_numpy(frames.copy()).float().div(255.0)


def before_sampling(p) -> None:
    """Before reForge samples (process_before_every_sampling), after its own Shift."""
    clip = _run["clip"]
    if clip is None:
        return
    from modules_forge import native_pipeline

    objects = p.sd_model.forge_objects
    unet = objects.unet
    sampling = unet.get_model_object("model_sampling")
    if clip.audio_shift != getattr(sampling, "audio_shift", clip.audio_shift):
        unet = native_pipeline.recipe("shift_av")(unet, sampling.shift, clip.audio_shift)
    for control in clip.controls:
        unet = native_pipeline.recipe("h3_fun")(
            unet, control_patch(control.model), objects.vae, control.strength, control.start, control.end,
            control_video=_pixels(control.frames), mask=None if control.mask is None else torch.from_numpy(control.mask),
            source_video=_pixels(control.source))
    objects.unet = unet


# --- the result ------------------------------------------------------------------------------------------------------


def replace_sound(p, clip: Clip) -> None:
    """The source's original sound in place of the generated one, cut or padded to the clip."""
    frames = getattr(p, "native_frames", None)
    if clip.sound is None or not frames:
        return
    from modules_forge import native_pipeline

    samples = math.ceil(len(frames[0]) / float(native_pipeline.fps(p)) * SAMPLE_RATE)
    sound, taken = torch.zeros(2, samples), torch.as_tensor(clip.sound, dtype=torch.float32)[:, :samples]
    sound[:, :taken.shape[1]] = taken
    p.native_audio, p.native_sample_rate = [sound] * len(frames), SAMPLE_RATE


def media(original):
    """native_pipeline.media: next to a saved video, what the preprocessors made of the control videos."""

    def wrapped(p, index, infotext, saved=None):
        results = original(p, index, infotext, saved)
        if results and saved is not None:
            from . import reforge
            for n, control in enumerate(getattr(p, "h3_controls", None) or []):
                if control.preprocessor and control.frames is not None:
                    path = f"{os.path.splitext(saved)[0]}-control{n + 1 if n else ''}.mp4"
                    try:
                        export_video(control.frames, None, path, ffmpeg=reforge._option("h3_ffmpeg_path", "") or "")
                        print(f"{TAG} control video saved to {path}")
                    except H3Error as e:  # the result itself is saved
                        print(f"{TAG} {e}")
        return results

    return wrapped

