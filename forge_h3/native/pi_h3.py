"""Lakonik's pi-H3 adapters (Lakonik/pi-H3, ComfyUI-piFlow): MiniMax H3 FL2VA in 2 or 4 steps, with audio.

An adapter without DWD (pi_h3_1_5_{2,4}step_adapter/diffusion_pytorch_model.safetensors, 503 MB) is in diffusers names:
- a rank-64 LoRA on transformer_blocks.N.attn.to_out.0, ff.net.0.proj and ff.net.2, which lora_keys.py already maps
  onto H3's fused layers;
- tensors that replace the model's own whole: every block's adaLN projection, transformer_blocks.N.adaln_proj.linear
  .weight [96768, 8] (the pruned build's rank-8 adaLN), and the final layer: norm_out.linear (its adaLN),
  norm_out.norm, proj_out (video) and audio_proj_out.
ComfyUI-piFlow sets those as "set" weight patches. Forge Neo's and ComfyUI's LoRA loaders take a "<key>.set_weight"
tensor as one, so load_lora() renames them and key_map() points each name at H3's weight; the LoRA loader does the
rest, merged or on the fly. check_patches() then makes sure each replaced tensor fits the loaded checkpoint.

The adapters with DWD (dwd_* tensors: a pixel head that decodes the last step without the VAE, and four blocks with
whole weights in place of the LoRA) are refused: the head is not ported, and the whole weights cannot replace a
quantized layer.

pi-H3 samples with Euler at CFG 1 on its own schedule (pi-Flow Scheduler, max_raw_t 1, final_step_size_scale 0.5 for
both step counts in pi-H3 1.5): raw t evenly from 1 down to 0.5 / (n - 0.5), through H3's flow shift 12 for the video;
the audio follows with shift 3 (MiniMaxH3SigmaShift 12 / 3 in its workflows). Torch only, so the CPU tests cover it.
"""

import os
import re

import torch

SHIFT_VIDEO = 12.0
SHIFT_AUDIO = 3.0
MAX_RAW_T = 1.0
FINAL_STEP_SIZE_SCALE = 0.5
STEPS = (2, 4)
INFOTEXT = "H3 pi-H3"
SET = ".set_weight"
PREFIX = "diffusion_model."
LORA_PREFIXES = ("transformer.", "")

# the final layer's tensors an adapter replaces: diffusers name -> H3's
FINAL = {
    "norm_out.linear.weight": "final_layer.adaln_proj.linear.weight",
    "norm_out.linear.bias": "final_layer.adaln_proj.linear.bias",
    "norm_out.norm.weight": "final_layer.norm.weight",
    "proj_out.weight": "final_layer.video_out.weight",
    "proj_out.bias": "final_layer.video_out.bias",
    "audio_proj_out.weight": "final_layer.audio_out.weight",
    "audio_proj_out.bias": "final_layer.audio_out.bias",
}
BLOCK_ADALN = re.compile(r"transformer_blocks\.(\d+)\.adaln_proj\.linear\.weight")
# the H3 weights a pi-H3 adapter sets, as Forge and ComfyUI name them in a patch
TARGET = re.compile(r"diffusion_model\.(blocks\.\d+\.adaln_proj\.linear\.weight|final_layer\.(adaln_proj\.linear\.(weight|"
                    r"bias)|norm\.weight|video_out\.(weight|bias)|audio_out\.(weight|bias)))")
# the weight whose "set" patch says a pi-H3 adapter is applied (no other LoRA replaces the final adaLN)
MARK_KEY = PREFIX + "final_layer.adaln_proj.linear.weight"
SIGNATURE = ("norm_out.linear.weight", "transformer_blocks.0.adaln_proj.linear.weight")
# a column of an adapter's adaLN this anti-aligned with the checkpoint's is the same basis vector with the other sign
FLIP_BELOW = -0.5
WEAK_BELOW = 0.2


def _strip(key: str) -> str:
    return key[len("transformer."):] if key.startswith("transformer.") else key


def is_adapter(lora) -> bool:
    """A pi-H3 (LakonLab) adapter by its tensors: the final layer's and the blocks' adaLN whole, and LoRA pairs."""
    if not isinstance(lora, dict) or not lora:
        return False
    names = {_strip(k) for k in lora if isinstance(k, str)}
    return all(s in names for s in SIGNATURE) and any(n.endswith(".lora_A.weight") for n in names)


def has_dwd(lora) -> bool:
    return any(isinstance(k, str) and _strip(k).startswith("dwd_") for k in lora)


def is_whole(key: str) -> bool:
    """Whether a tensor of the adapter replaces the model's own whole."""
    name = _strip(key)
    return name in FINAL or BLOCK_ADALN.fullmatch(name) is not None


def convert(lora: dict) -> dict:
    """The adapter with each whole tensor named "<name>.set_weight", as the LoRA loaders take a replaced weight."""
    return {(k + SET if isinstance(k, str) and is_whole(k) else k): v for k, v in lora.items()}


def wrap_load_lora(original):
    """The LoRA loader's load_lora(lora, to_load, ...) (Forge Neo returns (patches, unmatched), ComfyUI the patches):
    a pi-H3 adapter goes in with its whole tensors as set weights; a DWD adapter loads nothing, with a message."""
    import functools

    @functools.wraps(original)
    def load_lora(lora, to_load, *args, **kwargs):
        if is_adapter(lora):
            if has_dwd(lora):
                print("[MiniMax H3] pi-H3 adapters with DWD are not supported, so this one is not loaded: use "
                      "pi_h3_1_5_4step_adapter or pi_h3_1_5_2step_adapter (diffusion_pytorch_model.safetensors of "
                      "those folders in Lakonik/pi-H3)")
                return original({}, to_load, *args, **kwargs)
            lora = convert(lora)
        return original(lora, to_load, *args, **kwargs)

    load_lora._forge_h3_hook = True
    return load_lora


def key_map(diffusion_model, prefix: str = PREFIX) -> dict:
    """{LoRA key: weight key} for the tensors a pi-H3 adapter replaces, on an H3 DiT (the extension's or ComfyUI's:
    both name the blocks and the final layer alike); the loaders read "<LoRA key>.set_weight"."""
    names = {}
    for index in range(len(getattr(diffusion_model, "blocks", None) or ())):
        names[f"transformer_blocks.{index}.adaln_proj.linear.weight"] = f"blocks.{index}.adaln_proj.linear.weight"
    if getattr(diffusion_model, "final_layer", None) is not None:
        for name, target in FINAL.items():
            if _resolve(diffusion_model, target)[1] is not None:
                names[name] = target
    return {lp + name: prefix + target for lp in LORA_PREFIXES for name, target in names.items()}


def _resolve(root, path: str):
    """(module, tensor) of a dotted parameter path, (None, None) when it is not there."""
    module = root
    *parents, leaf = path.split(".")
    for part in parents:
        module = getattr(module, part, None)
        if module is None:
            return None, None
    tensor = getattr(module, leaf, None)
    return (module, tensor) if isinstance(tensor, torch.Tensor) else (None, None)


def _quantized(module, tensor) -> bool:
    # Forge Neo's quantized layers carry a layout; ComfyUI's hold a quantized tensor type
    if getattr(module, "layout_type", None) is not None:
        return True
    if tensor.dtype in (torch.int8, torch.uint8) or "quant" in type(tensor).__name__.lower():
        return True
    return str(tensor.dtype).startswith("torch.float8")


def _is_set(patch) -> bool:
    return isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "set" and len(patch[1]) >= 1


def align_columns(new: torch.Tensor, base: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """An adapter's pruned adaLN projection [out, rank] with each column turned to the sign of the checkpoint's: a
    pruned file stores the principal components of the time-embedding curve, which come with either sign per component
    (Comfy-Org's and Wan2GP's tables of one model differ in them, adaln_lora.py), and a projection reads them through its
    columns. A column clearly anti-aligned with the checkpoint's (cosine below FLIP_BELOW) is negated; one that is
    neither aligned nor anti-aligned is counted as weak. Returns (columns, flipped, weak)."""
    a, b = new.detach().to("cpu", torch.float64), base.detach().to("cpu", torch.float64)
    cosine = (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-30)
    flip = cosine < FLIP_BELOW
    weak = int(((cosine >= FLIP_BELOW) & (cosine < WEAK_BELOW)).sum())
    if not bool(flip.any()):
        return new, 0, weak
    signs = torch.where(flip, -1.0, 1.0).to(new.dtype)
    return new * signs.to(new.device), int(flip.sum()), weak


def check_patches(diffusion_model, patches: dict, filename=None) -> dict | None:
    """Forge's or ComfyUI's patches for an H3 DiT (weight key -> patch) with a pi-H3 adapter's set weights checked
    against the loaded checkpoint: each has to be there, at the same shape, on a layer that is not quantized; the adaLN
    columns take the checkpoint's signs (align_columns). Returns the patches to add, None when the adapter does not fit
    (nothing of it should load, the message says why); patches without set weights pass unchanged."""
    sets = {k: v for k, v in patches.items() if isinstance(k, str) and TARGET.fullmatch(k) and _is_set(v)}
    if not sets:
        return patches
    name = os.path.basename(str(filename)) if filename else "the pi-H3 adapter"
    out = dict(patches)
    problems, flipped, weak = [], 0, 0
    for key, patch in sets.items():
        tensor = patch[1][0]
        module, current = _resolve(diffusion_model, key[len(PREFIX):])
        if current is None:
            problems.append(f"this checkpoint has no {key[len(PREFIX):]}")
        elif _quantized(module, current):
            problems.append(f"{key[len(PREFIX):]} is quantized in this checkpoint")
        elif tuple(current.shape) != tuple(tensor.shape):
            problems.append(f"{key[len(PREFIX):]} is {tuple(current.shape)} in this checkpoint and "
                            f"{tuple(tensor.shape)} in the adapter")
        elif key.endswith("adaln_proj.linear.weight") and current.device.type != "meta":
            aligned, n_flip, n_weak = align_columns(tensor, current)
            out[key] = ("set", (aligned,) + tuple(patch[1][1:]))
            flipped, weak = flipped + n_flip, weak + n_weak
    if problems:
        build = ""
        if any("adaln_proj" in p and "in the adapter" in p for p in problems):
            build = (" pi-H3 is made for H3's pruned checkpoints (rank-8 adaLN, such as Comfy-Org's "
                     "minimax_h3_fl2va_pruned files); pick one of those.")
        print(f"[MiniMax H3] {name} does not fit this checkpoint, so it is not loaded: {problems[0]}"
              f"{f' (and {len(problems) - 1} more)' if len(problems) > 1 else ''}.{build}")
        return None
    if flipped:
        print(f"[MiniMax H3] {name}: {flipped} adaLN columns follow this checkpoint's signs of the time-embedding basis")
    if weak:
        print(f"[MiniMax H3] {name}: {weak} adaLN columns do not match this checkpoint's time-embedding basis well; "
              "pi-H3 is made for Comfy-Org's pruned FL2VA checkpoint")
    return out


def wrap_add_patches(original, is_h3):
    """A ModelPatcher.add_patches(patches, ...) whose pi-H3 set weights are checked first (check_patches); a misfit
    adapter adds nothing. Anything that is not an H3 DiT passes untouched."""
    import functools

    @functools.wraps(original)
    def add_patches(self, patches, *args, **kwargs):
        diffusion_model = getattr(getattr(self, "model", None), "diffusion_model", None)
        if isinstance(patches, dict) and patches and is_h3(diffusion_model):
            checked = check_patches(diffusion_model, patches, kwargs.get("filename"))
            patches = {} if checked is None else checked
        return original(self, patches, *args, **kwargs)

    add_patches._forge_h3_pi_h3 = True
    return add_patches


def _entries(unet, key):
    entries = list((getattr(unet, "patches", None) or {}).get(key, ()))
    for function in (getattr(unet, "weight_wrapper_patches", None) or {}).get(key, ()):
        entries += getattr(function, "patch", None) or []
    return entries


def strength(unet) -> float:
    """The strength a pi-H3 adapter is applied at in this UNet patcher (merged or on the fly), 0 without one."""
    found = [abs(float(entry[0])) for entry in _entries(unet, MARK_KEY) if len(entry) > 1 and _is_set(entry[1])]
    return max(found, default=0.0)


def sigmas(n, sigma_min=0.0, sigma_max=1.0, device=None, **kwargs) -> torch.Tensor:
    """pi-Flow Scheduler's video sigmas, n steps and the final 0: raw t from MAX_RAW_T evenly down to
    MAX_RAW_T * FINAL_STEP_SIZE_SCALE / (n - 1 + FINAL_STEP_SIZE_SCALE), through flow shift 12. Forge's scheduler
    arguments are taken and ignored. 2 steps: 1, 0.857, 0; 4 steps: 1, 0.968, 0.9, 0.667, 0."""
    n = max(int(n), 1)
    end = MAX_RAW_T * FINAL_STEP_SIZE_SCALE / (n - 1 + FINAL_STEP_SIZE_SCALE)
    t = torch.linspace(MAX_RAW_T, end, n, dtype=torch.float64)
    s = SHIFT_VIDEO * t / (1.0 + (SHIFT_VIDEO - 1.0) * t)
    return torch.cat([s, s.new_zeros(1)]).to(dtype=torch.float32, device=device)
