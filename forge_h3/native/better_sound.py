"""Better sound: the clip's audio redone by H3 without the generation's LoRAs, watching the finished clip.

A speed LoRA or adapter (Turbo, Acc 8-Step, pi-H3) can leave the sound metallic. As the_frizzy1's H3 Ultimate Max
workflow does (v1.3.1, its "Better sound"), a second, small pass runs after the clip is decoded:
1. the decoded frames are shrunk to about SMALL_AREA pixels (320x192 for 16:9) and encoded again by the video VAE;
2. that video latent is held still (a denoise mask of 0: its rows take the condition timestep and move nowhere), and the
   audio latent of the first pass is noised again from sigma ~0.97;
3. the DiT without the LoRAs (Forge's patcher from before the LoRAs were applied) denoises the audio alone in STEPS Euler
   steps at CFG 1, with the prompt, the reference pictures and audio, and the keyframes shrunk to the same size;
4. only that audio is kept: the picture stays the first pass's.

The schedule is ComfyUI's BasicScheduler "simple", STEPS steps at denoise DENOISE on H3's video shift 12; the audio runs
on its own sigma (shift 3) and steps by Euler there, as MiniMax's pipeline schedules it.

One difference from ComfyUI: there, the held video rows are fed the first pass's latent noised to each step's sigma
(KSamplerX0Inpaint), while the model labels them clean. Here they go in clean, as H3 takes a keyframe.
"""

import math
import time

import torch

from ..contracts import BETTER_SOUND_INFOTEXT
from .layout import time_shift_sigma

SMALL_AREA = 57600
ALIGN = 32
STEPS = 12
DENOISE = 0.9
SHIFT_VIDEO = 12.0
SHIFT_AUDIO = 3.0
INFOTEXT = BETTER_SOUND_INFOTEXT


def small_size(width: int, height: int) -> tuple[int, int]:
    """The size the clip is shrunk to for the sound pass: about SMALL_AREA pixels, sides in multiples of ALIGN (the
    workflow's max(64, round(sqrt(57600 * w / h) / 32) * 32)), never larger than the clip."""
    w = max(64, round(math.sqrt(SMALL_AREA * width / height) / ALIGN) * ALIGN)
    h = max(64, round(math.sqrt(SMALL_AREA * height / width) / ALIGN) * ALIGN)
    return min(w, max(ALIGN, width // ALIGN * ALIGN)), min(h, max(ALIGN, height // ALIGN * ALIGN))


def video_sigmas(steps: int = STEPS, denoise: float = DENOISE, shift: float = SHIFT_VIDEO) -> list[float]:
    """ComfyUI's BasicScheduler "simple" at a denoise below 1: int(steps / denoise) steps read from the shifted flow
    table (1000 timesteps), of which the last steps + 1 sigmas are kept."""
    total = max(int(steps / denoise), steps)
    table = [shift * t / (1.0 + (shift - 1.0) * t) for t in (i / 1000.0 for i in range(1, 1001))]
    stride = len(table) / total
    sigmas = [table[-(1 + int(x * stride))] for x in range(total)] + [0.0]
    return sigmas[-(steps + 1):]


def audio_sigmas(sigmas, shifts=(SHIFT_VIDEO, SHIFT_AUDIO)) -> list[float]:
    """The audio stream's sigma at each video sigma."""
    return [float(time_shift_sigma(float(s), *shifts)) if s > 0.0 else 0.0 for s in sigmas]


@torch.no_grad()
def redo(model, video: torch.Tensor, audio: torch.Tensor, noise: torch.Tensor, sigmas, shifts=(SHIFT_VIDEO, SHIFT_AUDIO),
         stop=None) -> torch.Tensor:
    """The audio latent denoised again from its first value: noised to the audio sigma of the first video sigma, then
    Euler steps on the audio's own sigma. model(video, audio_x, video_sigma) gives the audio velocity (d x / d sigma).
    stop() true ends early with the first pass's audio."""
    levels = audio_sigmas(sigmas, shifts)
    x = (1.0 - levels[0]) * audio + levels[0] * noise
    for i in range(len(sigmas) - 1):
        if stop is not None and stop():
            return audio
        velocity = model(video, x, float(sigmas[i]))
        x = x + (levels[i + 1] - levels[i]) * velocity.to(x)
    return x


def _interrupted() -> bool:
    try:
        from modules import shared
    except ImportError:
        return False
    state = getattr(shared, "state", None)
    return bool(getattr(state, "interrupted", False) or getattr(state, "skipped", False))


def _shrink(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    from ..resize import area_resize_to
    return area_resize_to(image, height, width)


def small_conditions(engine, width: int, height: int, frames: int) -> tuple[list, list]:
    """(keyframes, refs) for the sound pass: the first and last frames shrunk to its size and encoded again; a guide's
    audio kept, its video left out (the held clip already shows it); the references as they are, each on its own grid."""
    keyframes = []
    images = [(index, image) for index, image in ((0, engine.first_frame), (frames - 1, engine.last_frame))
              if image is not None]
    small = [_shrink(image.movedim(-1, 1).float(), width, height).movedim(1, -1) for _, image in images]
    for (index, _), latent in zip(images, engine._encode_images(small)):
        keyframes.append({"resolved_frame_index": index, "latent": latent})
    # only a guide carries audio among the keyframes (engine._encode_guide)
    for keyframe in engine.generation.keyframes:
        if keyframe.get("audio_latent") is not None:
            keyframes.append({"resolved_frame_index": keyframe["resolved_frame_index"],
                              "audio_latent": keyframe["audio_latent"]})
    return keyframes, list(engine.generation.refs)


def redo_with_engine(engine, frames: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """The sound pass on Forge Neo: frames [3, T, H, W] in [0, 1] as decoded, audio [1, 32, 2, T40] the first pass's
    latent (its own scale). Returns the new audio latent."""
    from backend import memory_management

    from .streams import StreamShapes

    generation = engine.generation
    states = getattr(engine, "positive_states", None)
    if states is None:
        print("[MiniMax H3] Better sound: the prompt's encoding is not at hand, so the clip keeps its sound")
        return audio
    started = time.perf_counter()
    count, (height, width) = frames.shape[1], frames.shape[-2:]
    w, h = small_size(width, height)
    small = _shrink(frames.detach().float().cpu(), w, h)                  # [3, T, h, w]
    video = engine._encode_video(small.movedim(0, -1))                     # [1, 24, T', h/16, w/16]
    keyframes, refs = small_conditions(engine, w, h, count)

    unet = engine.forge_objects_original.unet  # the DiT before this generation's LoRAs
    shapes = StreamShapes(video=tuple(video.shape), audio=tuple(audio.shape))
    packed = shapes.video_size + math.prod(shapes.audio[1:])
    memory = unet.model.memory_required([1, 1, 1, packed]) if hasattr(unet.model, "memory_required") else 0
    memory_management.load_models_gpu([unet], memory_required=memory)
    diffusion_model = unet.model.diffusion_model
    dtype = getattr(unet.model, "computation_dtype", None) or torch.bfloat16
    device = memory_management.get_torch_device()

    context = (states if states.ndim == 3 else states.unsqueeze(0)).to(device, dtype)
    payload = diffusion_model.condition_payload(context.shape[1], shapes, keyframes, refs, generation.vision_spans,
                                                generation.seed, 1.0)
    sigmas = video_sigmas()
    options = {"minimax_h3_sigma_shift_video": SHIFT_VIDEO, "minimax_h3_sigma_shift_audio": SHIFT_AUDIO,
               "sample_sigmas": torch.tensor(sigmas, dtype=torch.float32)}
    video = video.to(device, dtype)
    mask = torch.zeros((1, 1, *video.shape[2:]), device=device, dtype=dtype)

    def model(held, x, sigma):
        timestep = torch.full((1,), sigma * 1000.0, device=device, dtype=torch.float32)
        out = diffusion_model.forward_streams([held, x.to(device, dtype)], timestep, context, dict(options),
                                              minimax_payload=payload, denoise_mask=mask)
        return out[1].float()

    noise = torch.randn(audio.shape, generator=torch.Generator("cpu").manual_seed(int(generation.seed)),
                        dtype=torch.float32).to(device)
    redone = redo(model, video, audio.float().to(device), noise, sigmas, stop=_interrupted)
    print(f"[MiniMax H3] Better sound: the audio redone without the LoRAs at {w}x{h}, {STEPS} steps, "
          f"in {time.perf_counter() - started:.1f} s")
    return redone.to(audio.device, audio.dtype)
