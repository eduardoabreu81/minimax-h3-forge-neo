"""Wan2GP's pDMD LoRA (DeepBeepMeep/MiniMax-H3 loras/minimax_h3_pdmd_2nfe_bf16.safetensors): MiniMax-H3-Image and
P-H3-Image in 2 to 4 steps.

The LoRA is a student extracted from MiniMax's trainer (safetensors metadata: tag "PDMD 2-NFE ...", rank 128, alpha
128, so scale 1), in diffusers names: transformer.transformer_blocks.N.attn.to_q / to_k / to_v / to_out.0,
ff.net.0.proj, ff.net.2, and the same for transformer.token_refiner.refiner_blocks.N. lora_keys.py maps it onto H3's
fused layers. It has no AdaLN or output-head tensors.

It is trained on H3's own schedule: sigma = s t / (1 + (s - 1) t) with t = linspace(1, 0, n + 1) and s = 12, the
schedule Wan2GP samples MiniMax-H3-Image and P-H3-Image on at any step count but their native one (6 and 8). On
MiniMax-H3-Image each step weighs the six output heads by the share of their grid interval it covers (Wan2GP
h3_image_head_plans, dit.overlap_plan). Wan2GP's profiles: 2 or 4 steps, Euler, guidance 1, LoRA multiplier 1.

The LoRA is told apart by its file: the tag in its metadata, or "pdmd" in its name. Forge loads it through
lora_keys.load_lora_for_models, which marks the adapters it made (h3_pdmd), so the UNet patcher of a generation says
whether it is applied and at what strength, whatever other LoRAs come with it. Torch only, so the CPU tests cover it.
"""

import os

import torch

from ..contracts import H3_IMAGE, PH3_IMAGE

SHIFT = 12.0
# the step counts at which Wan2GP keeps each model's own schedule, the LoRA applied or not
NATIVE_STEPS = {H3_IMAGE: 6, PH3_IMAGE: 8}
TAG = "PDMD"
NAME = "pdmd"
MARK = "h3_pdmd"
INFOTEXT = "H3 pDMD"


def sigmas(n, sigma_min=0.0, sigma_max=1.0, device=None, **kwargs) -> torch.Tensor:
    """The schedule the LoRA is trained on, n steps and the final 0, in float32 as Wan2GP computes it (h3_image_sigmas,
    p_h3_image_sigmas). Forge's scheduler arguments are taken and ignored: the model's sigma bounds and the Shift slider
    do not apply. 2 steps: 1, 0.923, 0; 4 steps: 1, 0.973, 0.923, 0.8, 0."""
    t = torch.linspace(1.0, 0.0, max(int(n), 1) + 1, dtype=torch.float32)
    return (SHIFT * t / (1.0 + (SHIFT - 1.0) * t)).to(device=device)


def is_pdmd_file(filename) -> bool:
    """A pDMD LoRA by its file: "pdmd" in the name, or a metadata tag starting with PDMD (the header only is read)."""
    if not filename:
        return False
    if NAME in os.path.basename(str(filename)).lower():
        return True
    try:
        from safetensors import safe_open
        with safe_open(str(filename), framework="pt") as f:
            metadata = f.metadata() or {}
    except Exception:
        return False
    return str(metadata.get("tag", "")).strip().upper().startswith(TAG)


def patch_entries(unet):
    """Every (strength, adapter, strength_model, offset, transform) entry a UNet patcher holds: merged patches, and the
    on-the-fly ones of Automatic (fp16 LoRA)."""
    for entries in (getattr(unet, "patches", None) or {}).values():
        yield from entries
    for functions in (getattr(unet, "weight_wrapper_patches", None) or {}).values():
        for function in functions:
            yield from getattr(function, "patch", None) or ()


def mark(unet, tensors) -> int:
    """Marks the adapters of a UNet patcher made from these tensors (ids of the LoRA file's state dict) as pDMD; the mark
    lives on the adapter, so it follows every clone Forge makes for later LoRAs. Returns how many were marked."""
    marked = set()
    for entry in patch_entries(unet):
        adapter = entry[1]
        weights = getattr(adapter, "weights", None)
        if not isinstance(weights, (tuple, list)):
            continue
        if any(isinstance(w, torch.Tensor) and id(w) in tensors for w in weights):
            setattr(adapter, MARK, True)
            marked.add(id(adapter))
    return len(marked)


def strength(unet) -> float:
    """The strength the pDMD LoRA is applied at in this UNet patcher, 0 without it."""
    found = [abs(float(entry[0])) for entry in patch_entries(unet) if getattr(entry[1], MARK, False)]
    return max(found, default=0.0)
