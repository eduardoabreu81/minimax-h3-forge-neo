"""Diffusers-named LoRAs on H3's fused layers, through Forge's own LoRA loader.

Forge maps a LoRA's keys onto the model's weights with model_lora_keys_unet, which knows H3's own names
(diffusion_model.blocks.N.attn.qkv_proj ...) and nothing of the diffusers ones a LoRA extracted from MiniMax's trainer
uses (Wan2GP's pDMD, pdmd.py). This adds them for an H3 DiT, the way Forge's own maps add Flux's fused projections:

- attn.to_q / to_k / to_v -> rows 0, inner and 2 * inner of attn.qkv_proj, as Forge's (weight, (0, start, size))
  offset: the three updates land side by side, each on its own third of the fused rows (q, k, v, as dit.Attention
  splits them);
- attn.to_out.0 -> attn.out_proj; ff.net.2 -> mlp.fc2;
- ff.net.0.proj -> mlp.fc1 with lora.SWAP_HALVES: diffusers' SwiGLU keeps (up, gate), H3's fc1 (gate, up), so the
  update's two row halves trade places (as Wan2GP's own conversion swaps lora_B's halves);
- transformer_blocks.N -> blocks.N, token_refiner.refiner_blocks.N -> token_refiner.blocks.N; with and without the
  "transformer." prefix.

Forge merges these as it merges any patch (offset and transform included), and lora.low_rank keeps the quantized
matmul for them on the fly. load_lora_for_models also marks the adapters of a pDMD file (pdmd.mark).

A pi-H3 adapter also replaces some weights whole (pi_h3.py): the key map points their diffusers names at H3's weights
too, and load_lora takes them as set weights.

Both hooks hand anything that is not an H3 DiT to Forge untouched. Forge's sd_forge_lora imports them by name, so
install() replaces them in backend.patcher.lora (for a later import) and in its networks module (once imported); it is
called when the extension loads and again before each H3 generation's LoRAs are loaded.
"""

import functools
import logging
import sys

from . import pdmd, pi_h3
from .lora import SWAP_HALVES

logger = logging.getLogger("forge_h3")

PREFIX = "diffusion_model."
LORA_PREFIXES = ("transformer.", "")
# H3's block lists and their diffusers names
BLOCK_LISTS = (("blocks.", "transformer_blocks."), ("token_refiner.blocks.", "token_refiner.refiner_blocks."))
HOOKED = "_forge_h3_hook"


def is_h3_dit(diffusion_model) -> bool:
    from .transformer import MiniMaxH3Model
    return isinstance(diffusion_model, MiniMaxH3Model)


def _block(name):
    """(diffusers block name, child) of a direct child of an H3 block ("blocks.3.attn" -> ("transformer_blocks.3",
    "attn")), or None."""
    for native, diffusers in BLOCK_LISTS:
        if name.startswith(native):
            index, _, child = name[len(native):].partition(".")
            if index.isdigit() and child and "." not in child:
                return f"{diffusers}{index}", child
    return None


def diffusers_key_map(diffusion_model, prefix: str = PREFIX, attention=None, mlp=None) -> dict:
    """{LoRA key: Forge patch target} for the diffusers names of an H3 DiT's attention and MLP layers. A target is the
    weight's key, or (key, offset, transform) as Forge's add_patches takes it. attention and mlp: the DiT's layer
    classes when they are not the extension's own (ComfyUI's, on reForge; the layers have the same names and shapes)."""
    if attention is None or mlp is None:
        from .dit import MLP, Attention
        attention, mlp = Attention, MLP
    key_map = {}
    for name, module in diffusion_model.named_modules():
        block = _block(name)
        if block is None:
            continue
        base, child = block
        if child == "attn" and isinstance(module, attention):
            weight = f"{prefix}{name}.qkv_proj.weight"
            inner = module.heads * module.head_dim
            targets = {f"{base}.attn.to_{part}": (weight, (0, i * inner, inner)) for i, part in enumerate("qkv")}
            targets[f"{base}.attn.to_out.0"] = f"{prefix}{name}.out_proj.weight"
        elif child == "mlp" and isinstance(module, mlp):
            targets = {f"{base}.ff.net.0.proj": (f"{prefix}{name}.fc1.weight", None, SWAP_HALVES),
                       f"{base}.ff.net.2": f"{prefix}{name}.fc2.weight"}
        else:
            continue
        for lora_prefix in LORA_PREFIXES:
            key_map.update({lora_prefix + key: target for key, target in targets.items()})
    # the weights a pi-H3 adapter replaces whole
    key_map.update(pi_h3.key_map(diffusion_model, prefix))
    return key_map


def _hook_key_map(original):
    @functools.wraps(original)
    def model_lora_keys_unet(model, *args, **kwargs):
        key_map = original(model, *args, **kwargs)
        diffusion_model = getattr(model, "diffusion_model", None)
        if not is_h3_dit(diffusion_model):
            return key_map
        # a copy: Forge's key_map defaults to one dict shared by every call, which H3's names should not stay in
        return {**key_map, **diffusers_key_map(diffusion_model)}

    setattr(model_lora_keys_unet, HOOKED, True)
    return model_lora_keys_unet


def _hook_loader(original):
    @functools.wraps(original)
    def load_lora_for_models(model, clip, lora, *args, **kwargs):
        filename = kwargs.get("filename", args[2] if len(args) > 2 else None)
        diffusion_model = getattr(getattr(model, "model", None), "diffusion_model", None)
        watch = isinstance(lora, dict) and is_h3_dit(diffusion_model) and pdmd.is_pdmd_file(filename)
        tensors = {id(value) for value in lora.values()} if watch else set()
        result = original(model, clip, lora, *args, **kwargs)
        if watch:
            count = pdmd.mark(result[0], tensors)
            print(f"[MiniMax H3] pDMD LoRA: {count} patches; MiniMax-H3-Image and P-H3-Image sample it on its own "
                  "schedule (flow shift 12) away from their native step count")
        return result

    setattr(load_lora_for_models, HOOKED, True)
    return load_lora_for_models


def _replace(module, name, hook) -> None:
    function = getattr(module, name, None)
    if function is not None and not getattr(function, HOOKED, False):
        setattr(module, name, hook(function))


def install() -> None:
    """Hooks Forge's LoRA key map and loaders (idempotent)."""
    try:
        from backend.patcher import lora as forge_lora
    except ImportError:
        forge_lora = None  # outside Forge (the CPU tests)
    try:
        if forge_lora is not None:
            _replace(forge_lora, "model_lora_keys_unet", _hook_key_map)
            _replace(forge_lora, "load_lora", pi_h3.wrap_load_lora)
    except Exception as e:
        logger.warning(f"[MiniMax H3] could not add the diffusers LoRA names: {e}")
    networks = sys.modules.get("networks")
    if networks is not None and hasattr(networks, "load_lora_for_models"):
        _replace(networks, "model_lora_keys_unet", _hook_key_map)
        _replace(networks, "load_lora_for_models", _hook_loader)
        if hasattr(networks, "load_lora"):
            _replace(networks, "load_lora", pi_h3.wrap_load_lora)
