"""Wan2GP's int8 build of H3's text encoder (DeepBeepMeep/MiniMax-H3
Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8), saved by optimum-quanto, in the layout Forge
Neo's Qwen3-VL loader reads.

quanto stores a quantized linear as weight._data (int8, out x in) and weight._scale (one scale per output row, out x 1),
with input_scale / output_scale that its weight-only map ("activations": "none") never applies. That is ComfyUI's
int8_tensorwise with per-row scales and no rotation, which Forge's mixed-precision operations already run: the weight
and scale are renamed, each layer gets its comfy_quant marker, and the language model's prefix becomes the one the
Comfy-Org file uses. The tensors stay views of the file; only the small scales are copied to float32.
"""

import json

import torch

DATA, SCALE = ".weight._data", ".weight._scale"
UNUSED = (".input_scale", ".output_scale")
PREFIXES = {"language_model.": "model.", "model.language_model.": "model.", "model.visual.": "visual."}
LAYER_CONFIG = {"format": "int8_tensorwise"}


def is_quanto(sd) -> bool:
    return any(k.endswith(DATA) for k in sd)


def _marker() -> torch.Tensor:
    return torch.tensor(list(json.dumps(LAYER_CONFIG).encode("utf-8")), dtype=torch.uint8)


def _rename(key: str) -> str:
    for old, new in PREFIXES.items():
        if key.startswith(old):
            return new + key[len(old):]
    return key


def convert_text_encoder(sd: dict) -> dict:
    out = {}
    for key, value in sd.items():
        if key.endswith(UNUSED):
            continue
        if key.endswith(DATA):
            layer = _rename(key[: -len(DATA)])
            out[f"{layer}.weight"] = value
            out[f"{layer}.comfy_quant"] = _marker()
        elif key.endswith(SCALE):
            scale = value.to(torch.float32)
            out[f"{_rename(key[: -len(SCALE)])}.weight_scale"] = scale.reshape(-1, 1) if scale.ndim == 1 else scale
        else:
            out[_rename(key)] = value
    return out


def dequantize(data: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """What quanto computes for the weight: int8 rows times their scale."""
    return (data.to(torch.float32) * scale.to(torch.float32).reshape(-1, 1)).to(dtype)
