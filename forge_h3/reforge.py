"""MiniMax H3 on reForge (Panchovix).

reForge loads and samples H3 itself, on ComfyUI's code (comfy/ldm/minimax): video with sound, first and last frame,
Ref2VA, MiniMax-H3-Image from text. This module adds what its pipeline lacks for still images:
  - editing: reForge's own "Reference images" field, for MiniMax-H3-Image, P-H3-Image and stills (1 frame) of the video
    checkpoints, with an edit's own noise (native/edit_noise.py);
  - P-H3-Image: its text encoder and VAE, its 8-step sigma grid and its flow shifts;
  - the H3-Image LCM sampler and the H3-Image schedules;
  - MiniMax-H3-Image below 4 MP on a 4 MP canvas, and the Output scale;
  - the blank reference (the panel, reforge_ui.py);
  - Wan2GP's pDMD LoRA in 2 to 4 steps, Lakonik's pi-H3 adapter in 2 or 4 steps, and other LoRAs in diffusers names;
  - Regenerate 2K Detail on reForge's Hires. fix;
  - decoding through the Steppe translator and a FLUX.2 VAE;
  - snapback after an edit.
The video additions are in reforge_video.py and the files of other layouts in reforge_files.py.

The logic is the extension's own, shared with Forge Neo (native/, detail.py, blank_reference.py, resize.py). reForge's
pipeline has no hook for most of it, so some of its functions are wrapped in memory; each wrapper hands anything that is
not H3 to reForge's function untouched. No reForge file is edited.
"""

import functools
import hashlib
import os
import sys
import types
from dataclasses import dataclass, field

import torch

from . import blank_reference, detail, integration, reforge_files, reforge_video
from .contracts import (
    H3,
    H3_IMAGE,
    PH3_IMAGE,
    STILL_VARIANTS,
    VARIANT_LABELS,
    H3Error,
    max_references,
)
from .models import inspect_model
from .native import edit_noise, h3_image, lcm, pdmd, ph3, pi_h3, schedules, steppe
from .references import reference_size
from .resize import area_resize_to, scaled_size

TAG = "[MiniMax H3]"
SCRIPT_TITLE = "MiniMax H3"  # the title of the extension's script, as reForge lists it
VIDEO_FAMILY, IMAGE_FAMILY = "MiniMaxH3", "MiniMaxH3Image"  # reForge's family names: ComfyUI's model classes
FAMILIES = (VIDEO_FAMILY, IMAGE_FAMILY)
RECIPE = "h3_edit"
RECIPE_MODULE = "minimax_h3_extension"  # a module of the extension's own under modules_forge.comfy_recipes
FUNCTION = "h3_edit"
WRAPPED = "_forge_h3_wrapped"  # the names this module wrapped in a reForge module, kept in that module
PH3_NAME = "p-h3-image"
PH3_VARIANT = {"match": PH3_NAME, "defaults": {"steps": ph3.STEPS, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"}}

STEPPE_SETTING = "h3_steppe_translator"
FLUX2_SETTING = "h3_steppe_flux2_vae"
SNAPBACK_SETTING = "h3_snapback"
NO_FILE = "None"
SNAPBACK_INFOTEXT = "H3 Snapback"


def available() -> bool:
    """True on reForge: its family hints and ComfyUI's H3 import."""
    try:
        import comfy.ldm.minimax.model  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
        import modules_forge.native_pipeline  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


# what is wrapped or called, by module: check() refuses a reForge without any of them
REQUIRED = {
    "modules_forge.native_pipeline": ("generate", "image_recipe", "sample_sigmas", "hires", "upscale", "decode", "recipe",
                                      "notice", "fit", "fps", "conditioned", "media"),
    "modules_forge.role_loader": ("text_encoder_option", "automatic_text_encoder_option", "vae_file", "load_vae", "rejection"),
    "modules_forge.model_index": ("detect", "index", "scan", "files", "roots"),
    "comfy.utils": ("load_torch_file",),
    "modules_forge.comfy_recipes.minimax_h3": ("minimax_h3_image_conditioning", "minimax_h3_reference_to_video",
                                               "_image_refs", "_resize", "_encode_ref_audio", "temporal_shape",
                                               "minimax_h3_sigma_shift", "minimax_h3_fun_controlnet_apply"),
    "modules_forge.comfy_recipes.model_patch": ("load_model_patch",),
    "modules_forge.comfy_recipes.hunyuan": ("latent_upscale_model_loader",),
    "comfy.ldm.minimax.vae": ("PH3ImageVAE",),
    "comfy.ldm.minimax.model": ("Attention", "MLP", "FRAME_RESCALE", "MiniMaxH3Model"),
    "comfy.model_patcher": ("ModelPatcher",),
    "comfy.sample": ("prepare_noise",),
    "comfy.k_diffusion.sampling": ("default_noise_sampler",),
    "comfy.samplers": ("SCHEDULER_HANDLERS", "SchedulerHandler", "SCHEDULER_NAMES", "KSAMPLER_NAMES", "SAMPLER_NAMES"),
    "comfy.lora": ("model_lora_keys_unet", "load_lora"),
    "comfy.model_base": ("MiniMaxH3",),
    "modules.sd_schedulers": ("Scheduler", "schedulers_map", "schedulers"),
    "modules.sd_samplers": ("all_samplers", "all_samplers_map", "set_samplers"),
}


def check() -> list[str]:
    import importlib

    problems = []
    for name, wanted in REQUIRED.items():
        try:
            module = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [x for x in wanted if not hasattr(module, x)]
        if missing:
            problems.append(f"{name} has no {', '.join(missing)}")
    if not problems:
        from modules_forge import family_hints

        problems += [f"reForge has no {name} family" for name in FAMILIES if name not in family_hints.HINTS]
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def _option(name, default=None):
    from modules import shared
    return getattr(shared.opts, name, default)


# --- the running generation ------------------------------------------------------------------------------------------


@dataclass
class Still:
    """A still image being generated: its variant, the size reForge was asked for and the size it runs at."""
    variant: str
    output: tuple[int, int]
    canvas: tuple[int, int]
    plan: detail.Plan | None = None
    files: tuple[str, str] | None = None  # Regenerate 2K Detail: its LoRA and its latent upscaler
    window: blank_reference.Window | None = None
    pictures: list = field(default_factory=list)  # the edit's pictures, as reForge read them
    key: int = 0  # the order the edit's noise is shuffled in, 0 for a still from text (native/edit_noise.py)
    pdmd: float = 0.0
    latents: dict = field(default_factory=dict)  # the pictures' latents, for the prompt, the negative and the hires pass


# the still running now, or None: reForge runs one generation at a time
_run = {"still": None, "p": None, "pi_h3": False}
# the panel's Blank reference and video fields (reforge_video.settings) of the next generation, set by the script before
# reForge generates
_panel = {"blank": None, "video": None}


def family_of(p) -> str | None:
    """"MiniMaxH3" or "MiniMaxH3Image" when the loaded model is one, else None."""
    name = getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None)
    return name if name in FAMILIES else None


def variant_of(p) -> str | None:
    """The variant the loaded files make: MiniMax-H3-Image by its diffusion model, P-H3-Image by its VAE (its diffusion
    model is H3's own layout), else H3 video."""
    name = family_of(p)
    if name is None:
        return None
    if name == IMAGE_FAMILY:
        return H3_IMAGE
    from comfy.ldm.minimax.vae import PH3ImageVAE

    vae = getattr(getattr(p.sd_model, "forge_objects", None), "vae", None)
    return PH3_IMAGE if isinstance(getattr(vae, "first_stage_model", None), PH3ImageVAE) else H3


def is_still(p) -> bool:
    """One frame is a still image, as reForge counts it."""
    return (getattr(p, "frames", None) or 1) == 1


def pass_size(p) -> tuple[int, int]:
    """(width, height) of the pass being conditioned."""
    still = _run["still"]
    if getattr(p, "is_hr_pass", False):
        if still is not None and still.plan is not None:
            return still.canvas
        return int(p.hr_upscale_to_x), int(p.hr_upscale_to_y)
    return int(p.width), int(p.height)


def _notice(p, text: str) -> None:
    from modules_forge import native_pipeline
    native_pipeline.notice(p, text)


# --- the conditioning of a still -------------------------------------------------------------------------------------


class Encoder:
    """The VAE of a still's pictures, which encodes each one once."""

    def __init__(self, vae, latents: dict):
        self.vae, self.latents = vae, latents

    def encode(self, pixels):
        key = (tuple(pixels.shape), hashlib.sha1(pixels.contiguous().cpu().numpy().tobytes()).hexdigest())
        if key not in self.latents:
            self.latents[key] = self.vae.encode(pixels)
        return self.latents[key]


def encode_still(clip, text: str, vae, pictures: list, variant: str, width: int, height: int):
    """A prompt with the pictures it edits ((1, H, W, C) in [0, 1]), as ComfyUI's node of each model conditions it. The
    two H3 nodes are reForge's own copies; P-H3-Image's is written here, as reForge has none."""
    from modules_forge.comfy_recipes import minimax_h3

    if variant == H3_IMAGE:
        images = {f"image_{i + 1}": picture for i, picture in enumerate(pictures)}
        return minimax_h3.minimax_h3_image_conditioning(clip, text, width, height, vae=vae, images=images)[0]
    if not pictures:
        return clip.encode_from_tokens_scheduled(clip.tokenize(text))
    if variant == PH3_IMAGE:
        import node_helpers

        # its text encoder sees the pictures at 1 MP at most, the VAE at the generated area
        _, seen, refs = minimax_h3._image_refs(
            {f"image_{i + 1}": picture for i, picture in enumerate(pictures)}, vae,
            lambda w, h: ph3.size_within(w, h, ph3.VISION_PIXELS), lambda w, h: reference_size(w, h, width, height))
        conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(ph3.edit_prompt(text), images=seen))
        return node_helpers.conditioning_set_values(conditioning, {"minimax_refs": refs}) if refs else conditioning
    # a still of the video checkpoints: the reference node's conditioning; its latent, a clip's, is not used
    images = {f"ref_image_{i}": picture for i, picture in enumerate(pictures)}
    return minimax_h3.minimax_h3_reference_to_video(clip, text, width, height, 5, vae=vae, ref_images=images)[0]


def _above(sigma: float) -> float:
    """The next float32 above sigma, the dtype ComfyUI's sampler compares in."""
    return float(torch.nextafter(torch.tensor(sigma, dtype=torch.float32), torch.tensor(float("inf"))))


def encode_blank(clip, text: str, vae, width: int, height: int, window, percent_to_sigma) -> list:
    """The prompt with a black <Picture 1> for the window's part of the denoising, and without it for the rest: entries
    that ComfyUI's sampler keeps to their sigma ranges (an entry is left out above its timestep_start and below its
    timestep_end)."""
    side = blank_reference.BLANK_SIDE
    seen = encode_still(clip, text, vae, [torch.zeros(1, side, side, 3)], H3_IMAGE, width, height)
    if window.full:
        return seen
    plain = encode_still(clip, text, vae, [], H3_IMAGE, width, height)
    # the picture is seen where sigma_to < sigma <= sigma_from (blank_reference.active)
    sigma_from, sigma_to = blank_reference.thresholds(window, percent_to_sigma)
    sigma_from += 1e-6
    out = [[cond, dict(extra, timestep_start=sigma_from, timestep_end=_above(sigma_to))] for cond, extra in seen]
    if window.start > 0.0:
        out += [[cond, dict(extra, timestep_end=_above(sigma_from))] for cond, extra in plain]
    if window.end < 100.0:
        out += [[cond, dict(extra, timestep_start=sigma_to)] for cond, extra in plain]
    return out


def h3_edit(clip, prompt, vae=None, images=None):
    """The h3_edit recipe: reForge's Reference images. reForge calls it for the negative prompt (and for the prompt in
    img2img); the prompt of a still from noise goes through _image_recipe. A Ref2VA video has a recipe of its own, and
    its negative prompt stays text, as before the extension."""
    still, p = _run["still"], _run["p"]
    if still is None or _without_guidance(p) and getattr(p, "init_latent", None) is None:
        # the negative prompt has no effect at CFG 1: it does not need the pictures
        return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    return encode_still(clip, prompt, Encoder(vae, still.latents), list((images or {}).values()), still.variant, *pass_size(p))


def _without_guidance(p) -> bool:
    return float(p.cfg_scale) == 1.0 and (not getattr(p, "enable_hr", False) or float(getattr(p, "hr_cfg", 0) or 1.0) == 1.0)


def _image_recipe(original):
    """native_pipeline.image_recipe: the encoder of an image from noise."""

    def image_recipe(p, family):
        still = _run["still"]
        if still is None or getattr(p, "init_latent", None) is not None:
            return original(p, family)
        still.pictures = list(getattr(p, "_reference_pixels", None) or [])
        if not still.pictures and still.window is None:
            return original(p, family)
        from modules_forge import prompt_route

        vae, size = Encoder(p.sd_model.forge_objects.vae, still.latents), pass_size(p)
        limit = max_references(still.variant)
        if len(still.pictures) > limit:
            raise H3Error(f"{VARIANT_LABELS[still.variant]} takes up to {limit} reference pictures; "
                          f"{len(still.pictures)} were given.")
        still.key = edit_noise.pictures_key(still.pictures)

        def encoder(clip, route, text):
            text = prompt_route.text(route, text)
            if still.pictures:
                return encode_still(clip, text, vae, still.pictures, still.variant, *size)
            sampling = p.sd_model.forge_objects.unet.get_model_object("model_sampling")
            return encode_blank(clip, text, vae, *size, still.window, sampling.percent_to_sigma)
        return encoder

    return image_recipe


# --- the sampling ----------------------------------------------------------------------------------------------------


def own_noise(noise):
    """The noise of the running still's edit; any other noise as it came."""
    still = _run["still"]
    if still is None or not still.key:
        return noise
    width, height = pass_size(_run["p"])
    video = (1, 24, 1, height // 16, width // 16)
    if not getattr(noise, "is_nested", False):
        return edit_noise.shuffle(noise, still.key, video)
    import comfy.nested_tensor
    streams = list(noise.unbind())
    return comfy.nested_tensor.NestedTensor([edit_noise.shuffle(streams[0], still.key, video), *streams[1:]])


def _prepare_noise(original):
    """comfy.sample.prepare_noise: the noise every sampling starts from."""

    @functools.wraps(original)
    def prepare_noise(*args, **kwargs):
        return own_noise(original(*args, **kwargs))

    return prepare_noise


def _noise_sampler(original):
    """default_noise_sampler: the noise the LCM and the ancestral samplers add on the way."""

    @functools.wraps(original)
    def default_noise_sampler(*args, **kwargs):
        draw = original(*args, **kwargs)
        return lambda *sigmas, **named: own_noise(draw(*sigmas, **named))

    return default_noise_sampler


def pdmd_strength(unet) -> float:
    """The strength Wan2GP's pDMD LoRA is applied at in this unet, 0 without it: reForge keeps each patch's file name as
    its 6th element."""
    found = [abs(float(entry[0])) for entries in (getattr(unet, "patches", None) or {}).values() for entry in entries
             if len(entry) > 5 and pdmd.is_pdmd_file(entry[5])]
    return max(found, default=0.0)


def own_sigmas(still: Still, steps: int, hires: bool) -> tuple[torch.Tensor, str] | None:
    """The sigmas the model or its LoRA asks for whatever the Schedule type, with their infotext name; None for the ones
    of the Schedule type."""
    if hires and still.plan is not None:
        return torch.tensor([*still.plan.sigmas, 0.0], dtype=torch.float32), ""
    if still.pdmd > 0.0 and still.variant in STILL_VARIANTS and steps != pdmd.NATIVE_STEPS[still.variant]:
        return pdmd.sigmas(steps), "pDMD"
    if still.variant == PH3_IMAGE:
        return ph3.sigmas(steps), "P-H3-Image grid"
    return None


def _sample_sigmas(original):
    @functools.wraps(original)
    def sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, denoise=1.0, hires=False, **kwargs):
        still = _run["still"]
        if still is None and _run.get("pi_h3") and not hires:
            # a video with the pi-H3 adapter: its own schedule (before_sampling)
            partial = denoise is not None and 0.0 < denoise < 1.0
            sigmas = pi_h3.sigmas(max(steps, round(steps / denoise)) if partial else steps)
            p.extra_generation_params["H3 Sigmas"] = "pi-H3"
            return sigmas[-(steps + 1):] if partial else sigmas
        if still is not None:
            partial = denoise is not None and 0.0 < denoise < 1.0 and not (hires and still.plan is not None)
            total = max(steps, round(steps / denoise)) if partial else steps
            own = own_sigmas(still, total, hires)
            if own is not None:
                sigmas, name = own
                if name:
                    p.extra_generation_params["H3 Sigmas"] = name
                return sigmas[-(steps + 1):] if partial else sigmas
        return original(p, family, unet, latent, steps, sampler, scheduler, denoise=denoise, hires=hires, **kwargs)

    return sample_sigmas


def overlapped_heads(layer, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
    """ComfyUI's FinalLayer.forward for MiniMax-H3-Image away from its own steps: each output head weighs as much as the
    step overlaps its interval of the grid (native/dit.overlap_plan, Wan2GP's head plans), as the pDMD LoRA needs."""
    import comfy.ops

    from .native.dit import overlap_plan, pdd_step

    grid, heads = grids[0], layer.pdd_steps
    plan = overlap_plan(grid, *pdd_step(sigma, sample_sigmas)) if heads > 1 and sample_sigmas is not None else None
    if plan is None:
        return None
    start, stop, weights = plan
    shift, scale = layer.adaln_proj(t_emb)
    h = layer._modulate(x, shift, scale, video_seg)
    weights = weights.to(h)
    with comfy.ops.CastBiasWeightContext(layer.video_out, h, offloadable=True) as (weight, bias):
        rows, brows = weight.reshape(heads, -1, weight.shape[1]), bias.reshape(heads, -1)
        # head 0 is whole, the later ones are offsets from it
        first = max(start, 1)
        used = weights[first - start:]
        return [torch.nn.functional.linear(h, rows[0] + torch.einsum("n,noi->oi", used, rows[first:stop]),
                                           brows[0] + torch.einsum("n,no->o", used, brows[first:stop]))]


def overlap_wrapper(executor, *args, **kwargs):
    """ComfyUI's DIFFUSION_MODEL wrapper: the overlapped heads while the DiT runs."""
    layer = executor.class_obj.final_layer
    original = layer.forward

    def forward(*inputs):
        out = overlapped_heads(layer, *inputs)
        return original(*inputs) if out is None else out

    layer.forward = forward
    try:
        return executor(*args, **kwargs)
    finally:
        del layer.forward


def before_sampling(p) -> None:
    """Before reForge samples (process_before_every_sampling); it keeps this unet for the hires pass too."""
    still = _run["still"]
    _run["pi_h3"] = False
    if still is None:
        reforge_video.before_sampling(p)
        return use_pi_h3(p)
    unet = p.sd_model.forge_objects.unet
    still.pdmd = pdmd_strength(unet) if still.variant in STILL_VARIANTS else 0.0
    if still.variant == PH3_IMAGE:
        # both flow shifts at 1 (ComfyUI's MiniMaxH3SigmaShift 1.0 / 1.0 in its workflows)
        from modules_forge import native_pipeline
        unet = native_pipeline.recipe("shift_av")(unet, ph3.SHIFT, ph3.SHIFT)
        p.extra_generation_params.pop("Shift", None)
    if still.pdmd > 0.0:
        steps, usual = int(p.steps), pdmd.NATIVE_STEPS[still.variant]
        label = VARIANT_LABELS[still.variant]
        if steps == usual:
            p.extra_generation_params[pdmd.INFOTEXT] = "native schedule"
            print(f"{TAG} pDMD LoRA at {usual} steps: {label} keeps its own schedule (2 or 4 steps use the LoRA's)")
        else:
            p.extra_generation_params[pdmd.INFOTEXT] = f"flow shift {pdmd.SHIFT:g}"
            print(f"{TAG} pDMD LoRA: {label} samples {steps} steps on the LoRA's schedule (Schedule type is not used)")
            if still.variant == H3_IMAGE:
                import comfy.patcher_extension
                unet = unet.clone()
                unet.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "h3_pdmd", overlap_wrapper)
    p.sd_model.forge_objects.unet = unet


def use_pi_h3(p) -> None:
    """A video with Lakonik's pi-H3 adapter (native/pi_h3.py): both flow shifts at 12 / 3 (ComfyUI's MiniMaxH3SigmaShift
    in its workflows) and its own schedule, whatever the Schedule type, Shift and Audio shift."""
    unet = p.sd_model.forge_objects.unet
    strength = pi_h3.strength(unet)
    if strength <= 0.0:
        return
    from modules_forge import native_pipeline
    p.sd_model.forge_objects.unet = native_pipeline.recipe("shift_av")(unet, pi_h3.SHIFT_VIDEO, pi_h3.SHIFT_AUDIO)
    _run["pi_h3"] = True
    p.extra_generation_params[pi_h3.INFOTEXT] = f"flow shift {pi_h3.SHIFT_VIDEO:g} / {pi_h3.SHIFT_AUDIO:g}"
    advice = []
    if int(getattr(p, "steps", 0) or 0) not in pi_h3.STEPS:
        advice.append("2 or 4 steps")
    if strength != 1.0:
        advice.append("weight 1")
    if str(getattr(p, "sampler_name", "Euler")).lower() != "euler":
        advice.append("the Euler sampler")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1")
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"{TAG} pi-H3 adapter: {p.steps} steps on its own schedule, flow shift {pi_h3.SHIFT_VIDEO:g} for the video and "
          f"{pi_h3.SHIFT_AUDIO:g} for the audio (Schedule type, Shift and Audio shift are not used){note}")


def _is_h3_dit(diffusion_model) -> bool:
    import comfy.ldm.minimax.model as dit
    return isinstance(diffusion_model, dit.MiniMaxH3Model)


def wrap_add_patches() -> None:
    """ComfyUI's ModelPatcher.add_patches with a pi-H3 adapter's whole weights checked against the loaded H3 (pi_h3.py);
    anything else passes untouched."""
    import comfy.model_patcher
    patcher = comfy.model_patcher.ModelPatcher
    if not getattr(patcher.add_patches, "_forge_h3_pi_h3", False):
        patcher.add_patches = pi_h3.wrap_add_patches(patcher.add_patches, _is_h3_dit)


# --- Regenerate 2K Detail --------------------------------------------------------------------------------------------


def detail_plan(p, variant: str):
    """(plan, files) of Regenerate 2K Detail for a request with Hires. fix on; (None, None) leaves reForge's own Hires.
    fix to run, which MiniMax-H3-Image can, or stops P-H3-Image, which reForge cannot upscale (two latent streams)."""
    if not getattr(p, "enable_hr", False) or variant not in STILL_VARIANTS:
        return None, None
    from modules import model_dirs, shared
    try:
        plan = detail.plan(p, variant, tuple(shared.latent_upscale_modes))
        lora = detail.find_lora(model_dirs.lora_dirs())
        if lora is None:
            raise detail.missing_lora()
    except H3Error as reason:
        if variant == PH3_IMAGE:
            raise
        _notice(p, f"reForge's own Hires. fix runs, not Regenerate 2K Detail: {reason}")
        return None, None
    files = (lora, detail.upscaler_path())
    for line in detail.notes(p, plan, variant):
        print(f"{TAG} {line}")
    return plan, files


def detail_unet(unet, path: str):
    """A copy of the unet with the Regenerate 2K LoRA, for the detail pass only."""
    import comfy.lora
    import comfy.utils

    converted, key_map = detail.convert_lora(comfy.utils.load_torch_file(path, safe_load=True))
    unet = unet.clone()
    loaded = unet.add_patches(comfy.lora.load_lora(converted, key_map, log_missing=False), 1.0, filename=path)
    print(f"{TAG} Regenerate 2K LoRA {os.path.basename(path)}: {len(loaded)} weights for the detail pass")
    return unet


_upscaler = {"path": None, "patcher": None}


def upscaled_latent(video: torch.Tensor, height: int, width: int, path: str) -> torch.Tensor:
    """A still's latent [1, 24, 1, h, w] at [1, 24, 1, height, width], through the H3 latent upscaler (ComfyUI's model)."""
    import comfy.model_management as memory
    from modules_forge.comfy_recipes import hunyuan

    if _upscaler["path"] != path:
        _upscaler.update(path=path, patcher=hunyuan.latent_upscale_model_loader(path))
    patcher = _upscaler["patcher"]
    model, size = patcher.model, (video.shape[2], height, width)
    memory.load_models_gpu([patcher], memory_required=model.memory_required(video.shape, size))
    with torch.inference_mode():
        return model(video.to(device=patcher.load_device, dtype=model.get_dtype()), size).to(video)


def _upscale(original):
    """native_pipeline.upscale: the latent of the hires pass."""

    def upscale(p, family, vae, latent, *args, **kwargs):
        still = _run["still"]
        if still is None or still.plan is None:
            return original(p, family, vae, latent, *args, **kwargs)
        streams = list(latent.unbind()) if latent.is_nested else [latent]
        width, height = still.canvas
        streams[0] = upscaled_latent(streams[0], height // 16, width // 16, still.files[1])
        if not latent.is_nested:
            return streams[0]
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor(streams)

    return upscale


def _hires(original):
    """native_pipeline.hires: the detail pass, with its LoRA and Wan2GP's sampler."""

    def hires(p, family, unet, *args, **kwargs):
        still = _run["still"]
        if still is None or still.plan is None:
            return original(p, family, unet, *args, **kwargs)
        p.hr_second_pass_steps = still.plan.steps
        if not getattr(p, "hr_sampler_name", None):
            p.hr_sampler_name = detail.PHASE_2_SAMPLER
        p.extra_generation_params[detail.INFOTEXT] = still.plan.label()
        return original(p, family, detail_unet(unet, still.files[0]), *args, **kwargs)

    return hires


# --- the decoding ----------------------------------------------------------------------------------------------------


def vae_files() -> dict[str, str]:
    """{file name: path} of the VAE folders."""
    from modules_forge import model_index
    return {os.path.basename(path): path for path, _, _ in model_index.files(model_index.roots(("vae",))).values()}


def _role(path) -> str | None:
    """What an H3 file is (models.inspect_model), None for anything else."""
    try:
        item = inspect_model(path) if path else None
    except H3Error:
        return None
    return item.role if item is not None else None


def decoder_choices(role: str) -> list[str]:
    """The Steppe translators ("steppe") or FLUX.2 VAEs ("flux2_vae") in the VAE folders, for their settings."""
    return [NO_FILE] + sorted(name for name, path in vae_files().items() if _role(path) == role)


def steppe_files() -> tuple[str, str] | None:
    """The translator and the FLUX.2 VAE chosen in Settings; None when neither is."""
    names = [_option(setting, NO_FILE) or NO_FILE for setting in (STEPPE_SETTING, FLUX2_SETTING)]
    if names == [NO_FILE, NO_FILE]:
        return None
    if NO_FILE in names:
        raise H3Error("Decoding through the FLUX.2 VAE needs both files: choose the Steppe translator and the FLUX.2 VAE "
                      "under Settings > MiniMax H3, or neither.")
    found = vae_files()
    missing = [name for name in names if name not in found]
    if missing:
        raise H3Error(f"{' and '.join(missing)} not found in models/VAE: choose the decoder files again under Settings > "
                      "MiniMax H3.")
    return found[names[0]], found[names[1]]


_steppe = {"files": None, "patcher": None, "vae": None}


def _load_steppe(files: tuple[str, str]):
    if _steppe["files"] != files:
        import comfy.model_management as memory
        import comfy.model_patcher
        import comfy.sd
        import comfy.utils

        device = memory.vae_device()
        dtype = torch.bfloat16 if memory.should_use_bf16(device) else torch.float32
        translator = steppe.load_translator(comfy.utils.load_torch_file(files[0], safe_load=True), dtype)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(files[1], safe_load=True))
        vae.throw_exception_if_invalid()
        _steppe.update(files=files, vae=vae, patcher=comfy.model_patcher.ModelPatcher(
            translator, load_device=device, offload_device=memory.vae_offload_device()))
    return _steppe["patcher"], _steppe["vae"]


def steppe_decode(latent: torch.Tensor, files: tuple[str, str], seed: int) -> torch.Tensor:
    """A MiniMax-H3-Image latent [1, 24, 1, h, w] as pixels [1, H, W, 3], through the translator and the FLUX.2 VAE."""
    import comfy.model_management as memory

    patcher, vae = _load_steppe(files)
    model = patcher.model
    memory.load_models_gpu([patcher], memory_required=steppe.translate_memory(
        latent.shape, model.dtype, model.config.width, model.config.mlp_hidden))
    with torch.inference_mode():
        translated = steppe.translate(model, latent, seed=seed)
        if not bool(torch.isfinite(translated).all()):
            raise H3Error("The Steppe translator produced NaN or Inf values: set both decoder files under Settings > "
                          "MiniMax H3 to None to decode with the MiniMax-H3-Image VAE.")
        return vae.decode(translated)


def _decode(original):
    """native_pipeline.decode: the sampled latent as pixels."""

    def decode(vae, samples, *args, **kwargs):
        still = _run["still"]
        files = steppe_files() if still is not None and still.variant == H3_IMAGE else None
        if files is None:
            return original(vae, samples, *args, **kwargs)
        latent = samples.unbind()[0] if samples.is_nested else samples
        _run["p"].extra_generation_params["H3 Decoder"] = f"Steppe, {os.path.splitext(os.path.basename(files[1]))[0]}"
        return steppe_decode(latent, files, 0)

    return decode


def align_to(image, reference):
    """The edit moved back onto its picture's grid (both float [H, W, 3] arrays): an edit comes back zoomed by 0.5 to
    0.8 %, which a pixel comparison would take for a change. None when no alignment is found."""
    import cv2
    import numpy as np

    height, width = reference.shape[:2]
    scale = min(1.0, 768 / max(height, width))
    small = (max(int(width * scale), 1), max(int(height * scale), 1))

    def gray(x):
        return cv2.cvtColor(cv2.resize(x.astype(np.float32), small, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    warp = np.eye(2, 3, dtype=np.float32)
    try:
        found, warp = cv2.findTransformECC(gray(reference), gray(image), warp, cv2.MOTION_AFFINE,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
    except cv2.error:
        return None
    # a small zoom or shift is the model's; anything larger is a picture laid out anew
    if found < 0.6 or np.abs(warp[:, :2] - np.eye(2)).max() > 0.03 or np.abs(warp[:, 2]).max() > 0.03 * max(small):
        return None
    warp[:, 2] /= scale
    return cv2.warpAffine(image.astype(np.float32), warp, (width, height),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).clip(0.0, 1.0)


def snapback(image: torch.Tensor, picture: torch.Tensor) -> torch.Tensor | None:
    """An edit [3, H, W] with the parts it did not change put back from <Picture 1> ((1, h, w, C)), as Ideogram's
    snapback in reForge does it (its function and its settings), after undoing the edit's small zoom; None when the
    picture has other proportions or does not line up."""
    from modules_forge import family_hints
    from modules_forge.comfy_recipes import ideogram4
    from PIL import Image

    from .snapback import ASPECT_TOLERANCE

    height, width = image.shape[-2:]
    rows, columns = picture.shape[1:3]
    if abs((columns / rows) / (width / height) - 1.0) > ASPECT_TOLERANCE:
        return None
    import numpy as np

    pixels = picture[0, ..., :3].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    reference = np.asarray(Image.fromarray(pixels).resize((width, height), Image.Resampling.LANCZOS), np.float32) / 255.0
    aligned = align_to(image.movedim(0, -1).float().cpu().numpy(), reference)
    if aligned is None:
        return None
    values = {"change_threshold": 15.0, "blur": 8.0, "feather": 60.0, "shade_match": True}
    defaults = family_hints.HINTS.get("Ideogram46", {}).get("defaults", {}).get("recipes", {}).get("ideogram46_snapback")
    values.update({key: value for key, value in (defaults or {}).items() if key in values})
    out = ideogram4.snapback(torch.from_numpy(aligned), torch.from_numpy(reference), None, **values)
    return out.movedim(-1, 0).to(image).clamp(0, 1)


def finish_still(p, still: Still, decoded):
    """The decoded pictures at the size asked for: shrunk from the canvas, snapped back, then the Output scale."""
    label, fraction = integration.output_scale()
    out = []
    for image in decoded:
        width, height = still.output
        if (image.shape[-2], image.shape[-1]) != (height, width) and image.shape[-2] >= height and image.shape[-1] >= width:
            image = area_resize_to(image.float(), height, width).clamp(0, 1)
        if still.pictures and _option(SNAPBACK_SETTING, False):
            restored = snapback(image, still.pictures[0])
            if restored is None:
                _notice(p, "Snapback left this edit as it is: it does not line up with <Picture 1>")
            else:
                image, p.extra_generation_params[SNAPBACK_INFOTEXT] = restored, True
        if fraction < 1:
            image = area_resize_to(image.float(), scaled_size(image.shape[-2], fraction),
                                   scaled_size(image.shape[-1], fraction)).clamp(0, 1)
        out.append(image)
    if fraction < 1:
        p.extra_generation_params["H3 Output scale"] = label
    return type(decoded)(out)


# --- the generation --------------------------------------------------------------------------------------------------


def start_still(p, variant: str) -> Still:
    """The still of this request, checked; an H3Error says what to change."""
    from modules_forge import native_pipeline

    native_pipeline.fit(p, p.sd_model.family)  # the sides, rounded as reForge does
    width, height = int(p.width), int(p.height)
    from_noise = getattr(p, "init_latent", None) is None
    plan, files = detail_plan(p, variant) if from_noise else (None, None)
    output = (plan.width, plan.height) if plan is not None else (width, height)
    canvas = output
    if (variant == H3_IMAGE and from_noise and (plan is not None or not getattr(p, "enable_hr", False))
            and integration.small_size_choice() == integration.SMALL_SIZE_CANVAS):
        canvas = h3_image.canvas_size(*output, multiple=h3_image.CANVAS_MULTIPLE * (detail.SCALE if plan is not None else 1))
    window = _panel["blank"]
    if window is not None and (variant != H3_IMAGE or not from_noise or getattr(p, "reference_images", None)):
        _notice(p, "Blank reference is for MiniMax-H3-Image from text only; this generation runs without it")
        window = None
    if reforge_video.asks(_panel["video"]):
        _notice(p, "The H3 panel's Guide, Control and Soundtrack are for video; this still image runs without them")
    return Still(variant=variant, output=output, canvas=canvas, plan=plan, files=files, window=window)


def note_still(p, still: Still) -> None:
    """The still's entries in the infotext, under the names Forge Neo writes."""
    params = p.extra_generation_params
    if still.variant in STILL_VARIANTS:
        params["H3 Variant"] = VARIANT_LABELS[still.variant]
    if still.variant == H3_IMAGE:
        scale = detail.SCALE if still.plan is not None else 1
        size = f"{still.canvas[0]}x{still.canvas[1]}"
        first = f"{still.canvas[0] // scale}x{still.canvas[1] // scale}, "
        params[integration.GENERATION_SIZE_INFOTEXT] = (first if scale > 1 else "") + size
        if not getattr(p, "reference_images", None):
            params[blank_reference.INFOTEXT] = still.window.label() if still.window is not None else blank_reference.OFF
    pictures = len(getattr(p, "reference_images", None) or [])
    if pictures:
        params["H3 References"] = pictures
    if getattr(p, "sampler_name", None) == lcm.SAMPLER:
        first, last = lcm.noise_settings()
        if (first, last) != (lcm.S_NOISE_START, lcm.S_NOISE_END):
            params[lcm.S_NOISE_START_INFOTEXT], params[lcm.S_NOISE_END_INFOTEXT] = f"{first:g}", f"{last:g}"
    if still.canvas != still.output:
        print(f"{TAG} {still.output[0]}x{still.output[1]} is below 4 MP: generating at {still.canvas[0]}x{still.canvas[1]} "
              "and scaling down with an exact area filter (Settings > MiniMax H3)")


def start(p, args) -> None:
    """The script's process(): the panel's fields for this request; an API call may send fewer."""
    blank, blank_from, blank_to = (list(args) + [None] * 3)[:3]
    _panel["video"] = reforge_video.settings(args[3:])
    _panel["blank"] = blank_reference.window(
        blank, blank_reference.DEFAULT_START if blank_from is None else blank_from,
        blank_reference.DEFAULT_END if blank_to is None else blank_to)


def finish() -> None:
    _panel.update(blank=None, video=None)


def run_still(p, variant: str, original):
    still = start_still(p, variant)
    note_still(p, still)
    scale = detail.SCALE if still.plan is not None else 1
    asked = p.width, p.height
    _run.update(still=still, p=p)
    try:
        if getattr(p, "init_latent", None) is None:
            p.width, p.height = still.canvas[0] // scale, still.canvas[1] // scale
        return finish_still(p, still, original(p))
    finally:
        p.width, p.height = asked
        _run.update(still=None, p=None)


def _generate(original):
    """native_pipeline.generate: a whole batch, from the prompts to the pictures."""

    @functools.wraps(original)
    def generate(p):
        variant = variant_of(p)
        if variant is None:
            return original(p)
        if variant == PH3_IMAGE and not is_still(p):
            _notice(p, f"P-H3-Image makes still images only: {p.frames} frames run as 1")
            p.frames = 1
        if is_still(p):
            return run_still(p, variant, original)
        return reforge_video.run_video(p, original)

    return generate


# --- P-H3-Image's files ----------------------------------------------------------------------------------------------


def _selected(setting: str) -> str | None:
    value = _option(setting, "Automatic") or "Automatic"
    return None if value in ("Automatic", "auto", "None") else value


def _is_ph3_checkpoint(checkpoint_info) -> bool:
    return PH3_NAME in os.path.basename(getattr(checkpoint_info, "filename", None) or "").lower()


def _option_role(option) -> str | None:
    info = getattr(option, "te_info", None)
    return _role(getattr(info, "filename", None))


def _automatic_text_encoder_option(original):
    """role_loader.automatic_text_encoder_option: a P-H3-Image checkpoint takes its own text encoder."""

    def automatic_text_encoder_option(family, checkpoint_info):
        if getattr(family, "name", None) == VIDEO_FAMILY and _is_ph3_checkpoint(checkpoint_info):
            from modules import sd_text_encoder
            found = next((x for x in sd_text_encoder.text_encoder_options if _option_role(x) == "ph3_text_encoder"), None)
            if found is not None:
                return found
        return original(family, checkpoint_info)

    return automatic_text_encoder_option


def _text_encoder_option(original):
    """role_loader.text_encoder_option: reForge takes only text encoders of the model's usual size; P-H3-Image's 4B has a
    text connector that gives any H3 model the 32B's conditioning, so a chosen one stays."""

    def text_encoder_option(family, checkpoint_info, *args, **kwargs):
        selected = _selected("sd_text_encoder") if getattr(family, "name", None) in FAMILIES else None
        if selected is not None:
            from modules import sd_text_encoder
            option = next((x for x in sd_text_encoder.text_encoder_options if x.label == selected), None)
            if option is not None and _option_role(option) == "ph3_text_encoder":
                return option
        return original(family, checkpoint_info, *args, **kwargs)

    return text_encoder_option


def _vae_file(original):
    """role_loader.vae_file: a P-H3-Image checkpoint takes its own VAE when none is chosen, and no audio VAE (None) goes
    with that VAE, which has no sound to decode."""

    def vae_file(family, role, checkpoint_info):
        if getattr(family, "name", None) != VIDEO_FAMILY or role not in ("vae", "audio_vae"):
            return original(family, role, checkpoint_info)
        if role == "audio_vae":
            return None if _role(vae_file(family, "vae", checkpoint_info)) == "ph3_vae" else original(family, role, checkpoint_info)
        if _selected("sd_vae") is None and _is_ph3_checkpoint(checkpoint_info):
            found = next((path for _, path in sorted(vae_files().items()) if _role(path) == "ph3_vae"), None)
            if found is not None:
                return found
        return original(family, role, checkpoint_info)

    return vae_file


def _load_vae(original):
    @functools.wraps(original)
    def load_vae(path, *args, **kwargs):
        return None if path is None else original(path, *args, **kwargs)

    return load_vae


# --- LoRAs -----------------------------------------------------------------------------------------------------------


def _lora_keys(original):
    """comfy.lora.model_lora_keys_unet: ComfyUI knows H3's own names; this adds the diffusers ones (native/lora_keys.py)."""

    @functools.wraps(original)
    def model_lora_keys_unet(model, *args, **kwargs):
        key_map = original(model, *args, **kwargs)
        import comfy.ldm.minimax.model as dit
        import comfy.model_base
        if not isinstance(model, comfy.model_base.MiniMaxH3):
            return key_map
        from .native import lora_keys
        return {**key_map, **lora_keys.diffusers_key_map(model.diffusion_model, attention=dit.Attention, mlp=dit.MLP)}

    return model_lora_keys_unet


# --- registration ----------------------------------------------------------------------------------------------------


def sample_h3_image_lcm(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
    """The H3-Image LCM sampler (native/lcm.py) as a ComfyUI k-diffusion sampler."""
    extra_args = {} if extra_args is None else extra_args
    if noise_sampler is None:
        from comfy.k_diffusion.sampling import default_noise_sampler
        noise_sampler = default_noise_sampler(x, seed=extra_args.get("seed"))
    start, end = lcm.noise_settings()
    patcher = getattr(model.inner_model, "model_patcher", None)
    sampling = patcher.get_model_object("model_sampling") if patcher is not None else None
    noise_steps, added = int((sigmas[1:] > 0).sum()), 0
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * x.new_ones([x.shape[0]]), **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        x = denoised
        if sigmas[i + 1] > 0:
            noise = noise_sampler(sigmas[i], sigmas[i + 1]) * lcm.noise_scale(added, noise_steps, start, end)
            x = sampling.noise_scaling(sigmas[i + 1], noise, x) if sampling is not None else x + noise * sigmas[i + 1]
            added += 1
    return x


SAMPLER_FUNCTION = "sample_h3_image_lcm"


def register_sampler() -> None:
    """H3-Image LCM in ComfyUI's samplers, which reForge's native sampling reads, and in reForge's own list."""
    import comfy.k_diffusion.sampling
    import comfy.samplers
    from modules import sd_samplers, sd_samplers_common, sd_samplers_kdiffusion

    name = lcm.ALIASES[0]
    setattr(comfy.k_diffusion.sampling, SAMPLER_FUNCTION, torch.no_grad()(sample_h3_image_lcm))
    for names in (comfy.samplers.KSAMPLER_NAMES, comfy.samplers.SAMPLER_NAMES):
        if name not in names:
            names.append(name)
    if lcm.SAMPLER in sd_samplers.all_samplers_map:
        return  # a UI reload imports the script again
    entry = sd_samplers_common.SamplerData(
        lcm.SAMPLER, lambda model: sd_samplers_kdiffusion.KDiffusionSampler(sample_h3_image_lcm, model), list(lcm.ALIASES), {})
    sd_samplers.all_samplers.append(entry)
    sd_samplers.all_samplers_map[entry.name] = entry
    sd_samplers.set_samplers()


def register_schedules() -> None:
    """The H3-Image schedules in ComfyUI's table and in reForge's Schedule type list."""
    import comfy.samplers
    from modules import sd_schedulers

    hidden = _option("hide_schedulers") or ()
    every = getattr(sd_schedulers, "all_schedulers", None)
    for name, label, function in schedules.SCHEDULES:
        comfy.samplers.SCHEDULER_HANDLERS[name] = comfy.samplers.SchedulerHandler(
            lambda model_sampling, steps, function=function: function(steps))
        if name not in comfy.samplers.SCHEDULER_NAMES:
            comfy.samplers.SCHEDULER_NAMES.append(name)
        if label in sd_schedulers.schedulers_map:
            continue
        entry = sd_schedulers.Scheduler(name, label, function)
        if isinstance(every, list):
            every.append(entry)
        if label not in hidden:
            sd_schedulers.schedulers.append(entry)
        sd_schedulers.schedulers_map.update({name: entry, label: entry})


def add_settings(section) -> None:
    """The settings only reForge has: on Forge Neo these files are chosen under VAE / Text Encoder, and snapback is an
    extension of its own."""
    import gradio as gr
    from modules import shared

    shared.opts.add_option(STEPPE_SETTING, shared.OptionInfo(
        NO_FILE, "[H3] Steppe translator", gr.Dropdown, lambda: {"choices": decoder_choices("steppe")}, section=section)
        .info("MiniMax-H3-Image: with a FLUX.2 VAE below, decodes the picture through it, without the grain; put both "
              "files in models/VAE"))
    shared.opts.add_option(FLUX2_SETTING, shared.OptionInfo(
        NO_FILE, "[H3] FLUX.2 VAE for Steppe", gr.Dropdown, lambda: {"choices": decoder_choices("flux2_vae")},
        section=section))
    shared.opts.add_option(SNAPBACK_SETTING, shared.OptionInfo(False, "[H3] Snapback after an edit", section=section)
                           .info("still images: puts the parts an edit did not change back from the first reference "
                                 "picture, when both have the same proportions"))


def wrap(module, name: str, wrapper) -> None:
    """module.name replaced by wrapper(module.name), once: a UI reload imports the script again, and another extension
    may have wrapped the function since."""
    done = module.__dict__.setdefault(WRAPPED, set())
    if name not in done:
        done.add(name)
        setattr(module, name, wrapper(getattr(module, name)))


def mark_verified() -> None:
    """The extension's script in reForge's list of verified third-party scripts, for every family: it acts on H3 only, so
    reForge's "not verified with third-party scripts" notice need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:  # noqa: BLE001
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    if all(entry[0] != SCRIPT_TITLE.lower() for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((SCRIPT_TITLE.lower(), "*"),)


def register_recipe() -> None:
    from modules_forge import comfy_recipes, family_hints

    name = f"{comfy_recipes.__name__}.{RECIPE_MODULE}"
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name, "Recipes of the minimax-h3-forge-neo extension")
        sys.modules[name] = module
        setattr(comfy_recipes, RECIPE_MODULE, module)
    setattr(module, FUNCTION, h3_edit)
    family_hints.RECIPES[RECIPE] = {"function": f"{RECIPE_MODULE}.{FUNCTION}", "applies_to": "encode"}
    # P-H3-Image's text encoder is ComfyUI's only with this type; H3's 32B loads the same with any
    family_hints.CLIPTYPE[VIDEO_FAMILY] = "MINIMAX"
    for family in FAMILIES:
        hints = family_hints.HINTS[family]
        recipes = tuple(hints.get("recipes") or ())
        if RECIPE not in recipes:
            hints["recipes"] = recipes + (RECIPE,)
        hints.setdefault("defaults", {}).setdefault("recipes", {}).setdefault(RECIPE, {})
    # first, so that a name with both (p-h3-image_fl2va) is P-H3-Image's
    variants = family_hints.HINTS[VIDEO_FAMILY].get("variants") or {}
    family_hints.HINTS[VIDEO_FAMILY]["variants"] = {PH3_NAME: PH3_VARIANT, **{k: v for k, v in variants.items() if k != PH3_NAME}}
    # Euler leaves speckle on MiniMax-H3-Image's last steps, this sampler does not (native/lcm.py)
    family_hints.HINTS[IMAGE_FAMILY]["defaults"]["sampler"] = lcm.ALIASES[0]


def apply() -> None:
    import comfy.k_diffusion.sampling
    import comfy.lora
    import comfy.sample
    import comfy.utils
    from modules_forge import model_index, native_pipeline, role_loader

    mark_verified()
    register_sampler()
    register_schedules()
    register_recipe()
    for module, name, wrapper in (
            (native_pipeline, "generate", _generate), (native_pipeline, "image_recipe", _image_recipe),
            (native_pipeline, "sample_sigmas", _sample_sigmas), (native_pipeline, "upscale", _upscale),
            (native_pipeline, "hires", _hires), (native_pipeline, "decode", _decode),
            (native_pipeline, "conditioned", reforge_video.conditioned), (native_pipeline, "media", reforge_video.media),
            (role_loader, "automatic_text_encoder_option", _automatic_text_encoder_option),
            (role_loader, "text_encoder_option", _text_encoder_option), (role_loader, "vae_file", _vae_file),
            (role_loader, "load_vae", _load_vae), (comfy.lora, "model_lora_keys_unet", _lora_keys),
            (comfy.lora, "load_lora", pi_h3.wrap_load_lora),
            (comfy.sample, "prepare_noise", _prepare_noise), (comfy.k_diffusion.sampling, "default_noise_sampler", _noise_sampler),
            (comfy.utils, "load_torch_file", reforge_files.load_torch_file), (model_index, "detect", reforge_files.detect_file),
            (model_index, "index", reforge_files.index), (role_loader, "rejection", reforge_files.rejection)):
        wrap(module, name, wrapper)
    wrap_add_patches()
    reforge_files.list_new(FAMILIES)
    print(f"{TAG} reForge: edits with reference pictures, P-H3-Image, the H3-Image LCM sampler and schedules, pDMD, pi-H3 and "
          "Regenerate 2K Detail; video with a guide, a control video, a soundtrack and an audio shift; Wan2GP's files")

