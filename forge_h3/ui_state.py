"""Native Frames and mode presentation independent of Gradio."""

from .contracts import (
    DEFAULT_FRAMES,
    FPS,
    FRAME_STEP,
    MAX_FRAMES,
    MIN_FRAMES,
    align_frames,
)


def preset_frame_view(fps, value):
    """Restore Forge's native frame range using its preset capability resolver."""
    if fps > 1:
        return dict(minimum=1, maximum=fps * 15 + 1, step=fps,
                    label="Frames", value=value, visible=True)
    return dict(minimum=1, maximum=8, step=1, label="Batch Size", value=value, visible=True)


def frame_view(active, output, value, saved=None):
    if not active:
        return saved or {}
    value = DEFAULT_FRAMES if value is None else min(MAX_FRAMES, align_frames(value))
    return dict(minimum=MIN_FRAMES, maximum=MAX_FRAMES, step=FRAME_STEP, value=value,
                label="Frames", visible=output == "Video")


def _count(number, name):
    return f"{number} {name}{'' if number == 1 else 's'}"


def mode_text(output, frames, is_img2img, mode="fl2va", pictures=0, last_frame=False, media=0, guide=False,
              control=False, inpaint=False):
    """What the panel's inputs make with the selected checkpoint, for the line at its top: "First and last frame,
    5.17 s". mode: the checkpoint's (fl2va, ref2va); pictures: those in the ImageStitch gallery when it is on; media:
    the reference videos and audio clips. In img2img the input image always counts: H3 does not run without one."""
    if output != "Video":
        total = pictures + int(is_img2img)
        return f"Still image edited from {_count(total, 'picture')}" if total else "Still image from text"
    if mode == "ref2va":
        parts = [_count(n, name) for n, name in ((pictures + int(is_img2img), "picture"), (media, "video or audio file")) if n]
        text = f"References ({', '.join(parts)})" if parts else "Text to video, no references"
    else:
        last = bool(last_frame or pictures)
        text = {(True, True): "First and last frame", (True, False): "First frame", (False, True): "Last frame",
                (False, False): "Text to video"}[bool(is_img2img), last]
    extras = [name for name, used in (("guide", guide), ("inpainting", inpaint), ("motion control", control and not inpaint))
              if used]
    return f"{' + '.join([text] + extras)}, {int(frames) / FPS:.2f} s"
