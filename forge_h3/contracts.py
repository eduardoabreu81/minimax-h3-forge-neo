"""Generation contracts independent of Forge, CUDA and model libraries."""

import math
from dataclasses import dataclass

FPS = 24
# the infotext entry of the panel's Better sound box when it ran (native/better_sound.py)
BETTER_SOUND_INFOTEXT = "H3 Better sound"
SAMPLE_RATE = 32000
MIN_FRAMES = 5
MAX_FRAMES = 362
FRAME_STEP = 17
DEFAULT_FRAMES = 124
# H3's native image is one latent frame; the video grid above starts at 5
STILL_FRAMES = 1
# the audio stream's flow shift (ComfyUI's ModelSamplingMiniMaxH3 default and range)
AUDIO_SHIFT = 3.0
MIN_AUDIO_SHIFT = 0.01
MAX_AUDIO_SHIFT = 100.0
# FL2VA (text, first and last frame) and Ref2VA (reference pictures) checkpoints
MODES = ("fl2va", "ref2va")
# MiniMax H3; PrunaAI's P-H3-Image, an image-only derivative with the same DiT (or H3's with its LoRA), a Qwen3-VL 4B
# text encoder and a single-frame VAE; and MiniMax's own MiniMax-H3-Image, H3's DiT without the audio stream, with H3's
# text encoder and an image VAE. Both image models make still images, from text or edited from pictures
H3 = "h3"
PH3_IMAGE = "p-h3-image"
H3_IMAGE = "h3-image"
VARIANTS = (H3, PH3_IMAGE, H3_IMAGE)
STILL_VARIANTS = (PH3_IMAGE, H3_IMAGE)
VARIANT_LABELS = {H3: "MiniMax H3", PH3_IMAGE: "P-H3-Image", H3_IMAGE: "MiniMax-H3-Image"}
# the image models sample with both flow shifts at 1
PH3_SHIFT = 1.0
MAX_REFERENCES = 9
# MiniMax-H3-Image edits with up to 16 reference pictures (MiniMax-H3-Image README)
MAX_IMAGE_REFERENCES = 16
# Ref2VA reference audio (MiniMax-H3 README): up to 3 clips, each 2-15 seconds, 15 seconds in all
MAX_REF_AUDIOS = 3
MIN_REF_AUDIO_SECONDS = 2.0
MAX_REF_AUDIO_SECONDS = 15.0
# reference videos: up to 3, each 2-15 seconds, 15 seconds in all; at most 12 reference files of every kind together
MAX_REF_VIDEOS = 3
MIN_REF_VIDEO_SECONDS = 2.0
MAX_REF_VIDEO_SECONDS = 15.0
MAX_REF_FILES = 12
# the MP4's sound: H3's own audio, or the original sound of a source the request already has; H3 always generates
# new audio, which a guide or a reference video only steers
GENERATED_SOUNDTRACK = "Generated"
SOUNDTRACKS = (GENERATED_SOUNDTRACK, "Guide", "Control video", "Reference video 1")


def max_references(variant=H3):
    return MAX_IMAGE_REFERENCES if variant == H3_IMAGE else MAX_REFERENCES


class H3Error(RuntimeError):
    """An actionable configuration or generation failure."""


class GenerationCancelled(H3Error):
    pass


# Forge logs and swallows exceptions raised in script callbacks; a rejected H3 request is kept here and raised
# again from the model, which Forge calls directly
_pending_error = None


def set_pending_error(error):
    global _pending_error
    _pending_error = error


def raise_pending_error():
    if _pending_error is not None:
        raise _pending_error


def align_frames(value):
    value = int(value)
    return max(MIN_FRAMES, math.ceil((value - MIN_FRAMES) / FRAME_STEP) * FRAME_STEP + MIN_FRAMES)


def integer(value, label):
    try:
        result = int(value)
        if float(value) != result:
            raise ValueError
        return result
    except (TypeError, ValueError, OverflowError):
        raise H3Error(f"{label} must be an integer.") from None


@dataclass
class GenerationRequest:
    """What H3 adds to Forge's own generation settings: length, output kind, audio and conditioning pictures."""
    width: int = 832
    height: int = 480
    frames: int = DEFAULT_FRAMES
    output: str = "Video"
    include_audio: bool = True
    first_frame: bool = False
    last_frame: bool = False
    audio_shift: float = AUDIO_SHIFT
    mode: str = "fl2va"
    references: int = 0
    reference_audios: int = 0
    reference_videos: int = 0
    # a guide anchored at this pixel frame (negative counts from the end), None without one
    guide_frame: int | None = None
    # a Fun ControlNet with a control video and/or an inpainting mask (control.py)
    control: bool = False
    variant: str = H3

    def __post_init__(self):
        if self.output not in ("Video", "Still image"):
            raise H3Error("H3 output must be Video or Still image.")
        if self.variant not in VARIANTS:
            raise H3Error(f"Unknown H3 variant {self.variant!r}.")
        if self.variant in STILL_VARIANTS:
            self._check_still_variant()
        if self.mode not in MODES:
            raise H3Error(f"Unknown H3 mode {self.mode!r}.")
        if self.mode == "ref2va" and self.keyframes:
            raise H3Error("A Ref2VA checkpoint takes reference pictures, not a first or last frame. Select an FL2VA "
                          "checkpoint for those.")
        if self.mode == "fl2va" and self.references:
            raise H3Error("Reference pictures need a Ref2VA checkpoint.")
        if self.mode == "fl2va" and self.reference_audios:
            raise H3Error("Reference audio needs a Ref2VA checkpoint.")
        if self.mode == "fl2va" and self.reference_videos:
            raise H3Error("Reference videos need a Ref2VA checkpoint.")
        self.references = integer(self.references, "References")
        if not 0 <= self.references <= max_references(self.variant):
            if self.variant == H3_IMAGE:
                raise H3Error(f"MiniMax-H3-Image takes up to {MAX_IMAGE_REFERENCES} reference pictures.")
            raise H3Error(f"H3 Ref2VA takes up to {MAX_REFERENCES} reference pictures.")
        self.reference_audios = integer(self.reference_audios, "Reference audios")
        if not 0 <= self.reference_audios <= MAX_REF_AUDIOS:
            raise H3Error(f"H3 Ref2VA takes up to {MAX_REF_AUDIOS} reference audio clips.")
        self.reference_videos = integer(self.reference_videos, "Reference videos")
        if not 0 <= self.reference_videos <= MAX_REF_VIDEOS:
            raise H3Error(f"H3 Ref2VA takes up to {MAX_REF_VIDEOS} reference videos.")
        files = self.references + self.reference_audios + self.reference_videos
        # MiniMax-H3-Image takes pictures only, up to its own 16
        if files > max(MAX_REF_FILES, max_references(self.variant)):
            raise H3Error(f"H3 Ref2VA takes up to {MAX_REF_FILES} reference files in all; {files} were given.")
        if self.output == "Still image" and self.keyframes:
            raise H3Error("H3 Still image takes reference pictures, not a first or last frame.")
        self.width = integer(self.width, "Width")
        self.height = integer(self.height, "Height")
        if min(self.width, self.height) < 64 or self.width % 32 or self.height % 32:
            raise H3Error("H3 width and height must be multiples of 32, at least 64.")
        try:
            self.audio_shift = float(self.audio_shift)
        except (TypeError, ValueError):
            raise H3Error("H3 Audio shift must be a number.") from None
        if not MIN_AUDIO_SHIFT <= self.audio_shift <= MAX_AUDIO_SHIFT:
            raise H3Error(f"H3 Audio shift must be between {MIN_AUDIO_SHIFT} and {MAX_AUDIO_SHIFT:g}.")
        if self.output == "Still image":
            self.frames = STILL_FRAMES
            self.include_audio = False
        else:
            self.frames = integer(self.frames, "Frames")
            if not MIN_FRAMES <= self.frames <= MAX_FRAMES or (self.frames - MIN_FRAMES) % FRAME_STEP:
                raise H3Error("H3 Frames must follow 17n + 5, from 5 to 362 (for example 22 or 124).")
        if self.guide_frame is not None:
            self.guide_frame = integer(self.guide_frame, "Guide frame")
            if not 0 <= self.guide_index < self.frames:
                raise H3Error(f"H3 Guide frame {self.guide_frame} is outside the clip's {self.frames} frames "
                              f"(0 to {self.frames - 1}, or -1 to -{self.frames} from the end).")

    def _check_still_variant(self):
        name = VARIANT_LABELS[self.variant]
        if self.output != "Still image":
            raise H3Error(f"{name} makes still images only: set the H3 Output to Still image.")
        if self.reference_audios or self.reference_videos:
            raise H3Error(f"{name} takes pictures only: remove the reference audio and videos.")
        if self.guide_frame is not None:
            raise H3Error(f"{name} takes no H3 Guide: clear the guide video and audio.")
        if self.control:
            raise H3Error(f"{name} takes no Fun ControlNet: clear the H3 Control inputs.")
        self.audio_shift = PH3_SHIFT

    @property
    def guide_index(self):
        """The guide's pixel frame counted from the start (ComfyUI MiniMaxH3AddGuide resolved_frame_index)."""
        if self.guide_frame is None:
            return None
        return self.guide_frame if self.guide_frame >= 0 else self.frames + self.guide_frame

    @property
    def keyframes(self):
        return self.first_frame or self.last_frame

    @property
    def duration(self):
        return self.frames / FPS
