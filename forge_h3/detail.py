"""Regenerate 2K Detail for the image models (P-H3-Image, MiniMax-H3-Image), turned on with Forge's own Hires. fix.

The method is Wan2GP's two-phase P-H3-Image presets ("Regenerate 2K Detail (8 + 3 Steps)" and "pDMD 2 Steps +
Regenerate 2K Detail"): phase 1 composes the picture at half the width and height; LBH-123-AI's 3D latent upscaler
(native/latent_upscaler.py) doubles the latent; phase 2 noises it to sigma 0.7 and redraws the detail in 3 Euler steps
on the sigmas 0.7, 0.659794, 0.513173, with the Open-H3 Regenerate 2K LoRA active in phase 2 only. Wan2GP offers it for
P-H3-Image; MiniMax-H3-Image (one phase in Wan2GP) takes the same recipe here as an experiment: it samples with no
shift too, and the LoRA targets the DiT both models share.

Forge's Hires. fix drives it: Forge runs phase 1, hands its latent to the hires pass and runs that as img2img; the
script swaps the latent for the upscaled one, the schedule for the detail sigmas, and adds the LoRA to that pass's
UNet. The Hires. fix fields mean:

- Upscale by: 2 (or Resize width / height to twice the size); anything else is refused.
- Upscaler: a Latent mode, which the latent upscaler replaces (the others decode and re-encode the picture).
- Hires steps: the detail steps, 3 when left at 0; another count samples the same curve.
- Denoising strength: where the detail pass starts, Wan2GP's 0.7 by default; a lower value keeps faces closer, the
  three sigmas scaled by strength / 0.7 as Wan2GP's notes advise.
- Hires sampling method: Euler, as Wan2GP's phase 2, when left at "Use same sampler"; Hires schedule type does not
  apply (the detail sigmas replace it); Hires prompt and CFG are Forge's own.

The upscaler is downloaded once into models/latent_upscale_models (Apache-2.0); the LoRA (6.2 GB) is the user's to put
in Forge's LoRA folder, where it is recognized by its name or by its tensors.
"""

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

from .contracts import H3_IMAGE, STILL_VARIANTS, VARIANT_LABELS, H3Error

# Wan2GP's P-H3-Image presets: custom_sigmas "; 0.700000, 0.659794, 0.513173", switch_threshold 0.7, 3 steps of Euler
# (the video preset "H3 Regenerate 2K 2 Phases" has 0.909375, 0.857143, 0.666667 at flow shift 12: the same curve
# scaled by 0.909375 / 0.7)
PHASE_2_SIGMAS = (0.7, 0.659794, 0.513173)
START = PHASE_2_SIGMAS[0]
STEPS = len(PHASE_2_SIGMAS)
SCALE = 2
PHASE_2_SAMPLER = "Euler"

LORA_STEM = "open_h3_regenerate_2k_lora"
LORA_PAGE = "https://huggingface.co/DeepBeepMeep/MiniMax-H3/blob/main/loras/open_h3_regenerate_2k_lora.safetensors"
# the LoRA in diffusers' naming of the H3 DiT, rank 576; the IC variant (Ref2VA video only) has rank 384
LORA_SIGNATURE = "transformer.transformer_blocks.0.attn.to_q.lora_A.weight"
LORA_REFINER_SIGNATURE = "transformer.token_refiner.refiner_blocks.0.attn.to_q.lora_A.weight"
LORA_RANK = 576

INFOTEXT = "H3 2K Detail"
SAME_CHECKPOINT = ("", "Use same checkpoint", "None")
SAME_MODULES = "Use same choices"


@dataclass(frozen=True)
class Plan:
    """A generation with Regenerate 2K Detail: the final size (twice Forge's Width and Height), the detail steps and
    the sigmas they run from."""
    width: int
    height: int
    steps: int
    start: float

    @property
    def sigmas(self) -> tuple[float, ...]:
        return sigmas(self.start, self.steps)

    def label(self) -> str:
        return f"Regenerate 2K, {self.steps} steps from {self.start:g}"


def sigmas(start: float = START, steps: int = STEPS) -> tuple[float, ...]:
    """The detail pass's sigmas before the final 0: Wan2GP's three scaled to start at `start`, and for another step
    count the same curve read at evenly spaced points (its first and last point kept)."""
    curve = [s * start / START for s in PHASE_2_SIGMAS]
    steps = max(int(steps), 1)
    if steps == len(curve):
        return tuple(curve)
    if steps == 1:
        return (curve[0],)
    out = []
    for i in range(steps):
        position = i * (len(curve) - 1) / (steps - 1)
        lower = min(int(position), len(curve) - 2)
        out.append(curve[lower] + (curve[lower + 1] - curve[lower]) * (position - lower))
    return tuple(out)


def schedule(plan: Plan):
    """Forge's sampler_noise_scheduler_override for the detail pass. Forge's img2img sampling asks for a longer list
    (steps / denoising strength) and keeps its last steps + 1 entries: those are the detail sigmas and 0; the ones
    before fall evenly from 1, so the whole list still decreases (the PDD heads find each step's span in it)."""
    import torch

    tail = list(plan.sigmas) + [0.0]

    def override(n):
        count = int(n) + 1
        if count <= len(tail):
            return torch.tensor(tail[-count:], dtype=torch.float32)
        head = count - len(tail)
        start = tail[0]
        return torch.tensor([1.0 - (1.0 - start) * i / head for i in range(head)] + tail, dtype=torch.float32)

    return override


def _hires_target(p) -> tuple[int, int]:
    """Forge's hires size (StableDiffusionProcessingTxt2Img.calculate_target_resolution) for the base size."""
    width, height = int(p.width), int(p.height)
    resize_x, resize_y = int(getattr(p, "hr_resize_x", 0) or 0), int(getattr(p, "hr_resize_y", 0) or 0)
    if resize_x == 0 and resize_y == 0:
        scale = float(getattr(p, "hr_scale", SCALE) or 0)
        return round(width * scale), round(height * scale)
    if resize_y == 0:
        return resize_x, round(resize_x * height / width)
    if resize_x == 0:
        return round(resize_y * width / height), resize_y
    return resize_x, resize_y


def plan(p, variant, latent_modes=(), old_hires=False) -> Plan | None:
    """The Regenerate 2K Detail plan of a txt2img request with Hires. fix on, None with it off; an H3Error says which
    Hires. fix setting to change."""
    if getattr(p, "txt2img_upscale", False):
        raise H3Error("Hires. fix's upscale of a finished picture is not available for H3: generate again with "
                      "Hires. fix on.")
    if not getattr(p, "enable_hr", False):
        return None
    if variant not in STILL_VARIANTS:
        raise H3Error("Disable Hires. fix for H3 video generation.")
    name = VARIANT_LABELS[variant]
    if old_hires:
        raise H3Error("Regenerate 2K Detail needs Forge's current Hires. fix sizes: turn off Settings > Upscaling > "
                      "the old hires fix width and height behaviour.")
    width, height = int(p.width), int(p.height)
    final = (SCALE * width, SCALE * height)
    target = _hires_target(p)
    if target != final:
        raise H3Error(f"{name} Regenerate 2K Detail doubles the picture: set Hires. fix to Upscale by 2, with Resize "
                      f"width and height at 0 ({width}x{height} becomes {final[0]}x{final[1]}; the settings give "
                      f"{target[0]}x{target[1]}).")
    upscaler = getattr(p, "hr_upscaler", None)
    if upscaler is not None and upscaler not in latent_modes:
        raise H3Error(f"{name} Regenerate 2K Detail enlarges the latent with the MiniMax H3 latent upscaler: set "
                      f"Hires. fix's Upscaler to Latent ({upscaler} would decode and re-encode the picture).")
    if getattr(p, "hr_checkpoint_name", None) not in (None, *SAME_CHECKPOINT):
        raise H3Error("Regenerate 2K Detail runs both passes on the same H3 checkpoint: set Hires checkpoint to "
                      "Use same checkpoint.")
    modules = getattr(p, "hr_additional_modules", None)
    if isinstance(modules, list) and SAME_MODULES not in modules:
        raise H3Error("Regenerate 2K Detail runs both passes with the same text encoder and VAE: set the Hires. fix "
                      f"modules to {SAME_MODULES}.")
    try:
        start = float(getattr(p, "denoising_strength", START))
    except (TypeError, ValueError):
        start = -1.0
    if not 0.0 < start <= 1.0:
        raise H3Error("Regenerate 2K Detail starts the detail pass at the Denoising strength (0.7 as Wan2GP, lower keeps "
                      "faces closer): set it above 0 and at most 1.")
    steps = int(getattr(p, "hr_second_pass_steps", 0) or 0) or STEPS
    return Plan(width=final[0], height=final[1], steps=steps, start=start)


def notes(p, plan: Plan, variant) -> list[str]:
    """The console lines that say how the Hires. fix fields are used, and what differs from the recipe."""
    lines = [f"{VARIANT_LABELS[variant]} Regenerate 2K Detail: {p.width}x{p.height}, the latent doubled by the MiniMax "
             f"H3 latent upscaler, then {plan.steps} detail steps at {plan.width}x{plan.height} from sigma "
             f"{plan.start:g} with the Open-H3 Regenerate 2K LoRA (the Hires. fix upscaler and schedule type are not "
             "used). Faces and people can change; a lower Denoising strength keeps them closer"]
    if variant == H3_IMAGE:
        lines.append("Regenerate 2K Detail on MiniMax-H3-Image is experimental: Wan2GP made it for P-H3-Image")
    sampler = getattr(p, "hr_sampler_name", None) or getattr(p, "sampler_name", None)
    if sampler != PHASE_2_SAMPLER:
        lines.append(f"the detail pass is made for the Euler sampler; Hires sampling method is {sampler}")
    if float(getattr(p, "hr_cfg", 1.0) or 1.0) != 1.0:
        lines.append(f"the detail pass is made for CFG 1; Hires CFG Scale is {p.hr_cfg:g}")
    return lines


# the LoRA file


_headers = {}


def read_header(path) -> dict:
    """A safetensors file's header (tensor name -> dtype, shape, offsets, plus __metadata__), cached by size and
    modification time; {} when it is not one."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _headers:
        header = {}
        try:
            with open(path, "rb") as file:
                size = struct.unpack("<Q", file.read(8))[0]
                if 2 <= size <= min(stat.st_size - 8, 64 * 1024 * 1024):
                    header = json.loads(file.read(size))
        except (OSError, ValueError, struct.error):
            header = {}
        _headers[key] = header if isinstance(header, dict) else {}
    return _headers[key]


def is_regenerate_lora(header: dict) -> bool:
    """The Open-H3 Regenerate 2K LoRA: diffusers names of the H3 DiT, with the token refiner, at rank 576."""
    entry = header.get(LORA_SIGNATURE)
    shape = tuple(entry.get("shape", ())) if isinstance(entry, dict) else ()
    return len(shape) == 2 and shape[0] == LORA_RANK and LORA_REFINER_SIGNATURE in header


def find_lora(folders) -> str | None:
    """The Regenerate 2K LoRA in Forge's LoRA folders: a file named after it first, else any file holding it."""
    candidates = []
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        for root, _dirs, files in os.walk(folder, followlinks=True):
            candidates += [os.path.join(root, name) for name in files if name.lower().endswith(".safetensors")]
    candidates.sort(key=lambda path: (LORA_STEM not in Path(path).stem.lower(), path.lower()))
    return next((path for path in candidates if is_regenerate_lora(read_header(path))), None)


def missing_lora() -> H3Error:
    return H3Error(f"Regenerate 2K Detail needs the Open-H3 Regenerate 2K LoRA ({LORA_STEM}.safetensors, 6.2 GB): "
                   f"download it from {LORA_PAGE} into models/Lora. It is applied to the detail pass by itself, not "
                   "from the prompt.")


def _native_module(module: str) -> str | None:
    """A diffusers module name of the H3 DiT (without the transformer. prefix) as the extension's DiT names it."""
    for source, target in (("token_refiner.refiner_blocks.", "token_refiner.blocks."), ("transformer_blocks.", "blocks.")):
        if module.startswith(source):
            module = target + module[len(source):]
            break
    else:
        return None
    for source, target in ((".attn.to_out.0", ".attn.out_proj"), (".ff.net.2", ".mlp.fc2")):
        if module.endswith(source):
            return module[:-len(source)] + target
    return module


def convert_lora(lora: dict) -> tuple[dict, dict]:
    """The LoRA's tensors and a key map for Forge's load_lora onto the extension's DiT, whose q, k and v share one
    qkv_proj (q, then k, then v rows) and whose fc1 holds the gate half before the up half (diffusers' ff.net.0.proj
    the other way round, as Wan2GP swaps it): to_q / to_k / to_v become row ranges of qkv_proj, ff.net.0.proj two row
    ranges of fc1 with the halves of its up matrix swapped. Keys it does not know stay out of the map."""
    out, key_map = dict(lora), {}
    downs = [key[:-len(".lora_A.weight")] for key in lora if key.endswith(".lora_A.weight")]
    for name in downs:
        up = lora.get(f"{name}.lora_B.weight")
        if up is None or not name.startswith("transformer."):
            continue
        module = name[len("transformer."):]
        native = _native_module(module)
        if native is None:
            continue
        rows = int(up.shape[0])
        projection = next((i for i, part in enumerate((".attn.to_q", ".attn.to_k", ".attn.to_v")) if native.endswith(part)), None)
        if projection is not None:
            target = f"diffusion_model.{native[:-len('.attn.to_q')]}.attn.qkv_proj.weight"
            key_map[name] = (target, (0, projection * rows, rows))
        elif native.endswith(".ff.net.0.proj"):
            target = f"diffusion_model.{native[:-len('.ff.net.0.proj')]}.mlp.fc1.weight"
            half = rows // 2
            for part, rows_up, offset in (("gate", up[half:], 0), ("up", up[:half], half)):
                alias = f"{name}#{part}"
                out[f"{alias}.lora_A.weight"] = lora[f"{name}.lora_A.weight"]
                out[f"{alias}.lora_B.weight"] = rows_up
                if f"{name}.alpha" in lora:
                    out[f"{alias}.alpha"] = lora[f"{name}.alpha"]
                key_map[alias] = (target, (0, offset, half))
            for suffix in (".lora_A.weight", ".lora_B.weight", ".alpha"):
                out.pop(f"{name}{suffix}", None)
        else:
            key_map[name] = f"diffusion_model.{native}.weight"
    return out, key_map


# Forge glue: kept apart so the tests can stand in for them


def lora_patches(path: str) -> dict:
    """The LoRA as Forge's patch dict for the extension's DiT."""
    from backend.patcher.lora import load_lora
    from backend.utils import load_torch_file

    converted, key_map = convert_lora(load_torch_file(path))
    patches, unmatched = load_lora(converted, key_map)
    if unmatched:
        print(f"[MiniMax H3] Regenerate 2K LoRA: {len(unmatched)} tensors not used")
    return patches


def apply_lora(engine, path: str) -> int:
    """Adds the LoRA to this pass's copy of the UNet patcher, as Forge adds a prompt's LoRA; the next generation starts
    from Forge's own patcher again. Returns the number of patched weights."""
    try:
        from backend.args import dynamic_args
        online = bool(getattr(dynamic_args, "online_lora", False))
    except ImportError:
        online = False
    unet = engine.forge_objects.unet.clone()
    loaded = unet.add_patches(filename=path, patches=lora_patches(path), strength_patch=1.0, online_mode=online)
    engine.forge_objects.unet = unet
    print(f"[MiniMax H3] Regenerate 2K LoRA {Path(path).name}: {len(loaded)} weights for the detail pass")
    return len(loaded)


def upscaler_folder() -> str:
    from modules import paths_internal

    from .native import latent_upscaler
    return os.path.join(paths_internal.models_path, latent_upscaler.FOLDER)


def find_upscaler(folder: str) -> str | None:
    from .native import latent_upscaler
    if not os.path.isdir(folder):
        return None
    for name in latent_upscaler.KNOWN_NAMES:
        path = os.path.join(folder, name)
        if latent_upscaler.is_upscaler(read_header(path)):
            return path
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.lower().endswith(".safetensors") and latent_upscaler.is_upscaler(read_header(path)):
            return path
    return None


def upscaler_path() -> str:
    """The latent upscaler in models/latent_upscale_models, downloaded there once (0.69 GB) with Forge's downloader."""
    from .native import latent_upscaler
    folder = upscaler_folder()
    path = find_upscaler(folder)
    if path is not None:
        return path
    from modules.util import load_file_from_url
    print(f"[MiniMax H3] Regenerate 2K Detail: downloading the MiniMax H3 latent upscaler (LBH-123-AI, Apache-2.0, "
          f"0.69 GB) into {folder}")
    try:
        path = load_file_from_url(latent_upscaler.URL, model_dir=folder, file_name=latent_upscaler.FILE_NAME)
    except Exception as e:
        raise H3Error(f"Could not download the MiniMax H3 latent upscaler ({e}). Put {latent_upscaler.FILE_NAME} from "
                      "huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler in models/latent_upscale_models.") from e
    if not latent_upscaler.is_upscaler(read_header(path)):
        raise H3Error(f"{path} is not the MiniMax H3 3D latent upscaler: delete it and generate again.")
    return path


_upscaler = {}


def _upscaler_model(path: str):
    """The upscaler as a Forge ModelPatcher, built once per file (bf16 where the GPU runs it, fp16 otherwise)."""
    import torch
    from backend import memory_management
    from backend.patcher.base import ModelPatcher
    from backend.utils import load_torch_file

    from .native import latent_upscaler
    if _upscaler.get("path") != path:
        _upscaler.clear()
        device = memory_management.get_torch_device()
        use_bf16 = getattr(memory_management, "should_use_bf16", lambda *a, **k: False)(device)
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        model = latent_upscaler.build(load_torch_file(path), dtype)
        _upscaler.update(path=path, patcher=ModelPatcher(model, load_device=device,
                                                         offload_device=memory_management.unet_offload_device()))
    return _upscaler["patcher"]


def upscale_latent(latent, height: int, width: int, path: str):
    """A phase-1 DiT latent [1, 24, 1, h, w] doubled to [1, 24, 1, height, width] (latent cells), on the CPU."""
    from backend import memory_management

    from .native import latent_upscaler
    patcher = _upscaler_model(path)
    model = patcher.model
    memory_management.load_models_gpu([patcher], memory_required=latent_upscaler.working_memory(
        latent.shape, height, width, model.conv_in.weight.dtype))
    device = model.conv_in.weight.device
    return latent_upscaler.upscale(model, latent.to(device), height, width).cpu()
