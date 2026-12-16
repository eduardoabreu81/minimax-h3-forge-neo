"""Wan2GP's MiniMax H3 files (DeepBeepMeep/MiniMax-H3) on reForge, which reads Comfy-Org's layout only:
  - diffusion models in bf16, whose attention rows are stored head by head (models.dit_qkv_layout);
  - MiniMax-H3-Image, whose six output heads have tensors of their own and whose metadata has no sigma grid;
  - the int8 text encoder, saved by optimum-quanto;
  - the "qkv_split" VAEs, whose decoder rows are grouped, Sol-H3-VAE under H3's block names, and the image VAE.

Each file is converted in memory as reForge reads it, with the code Forge Neo uses (native/detect.py, native/quanto.py,
native/vae.py), and classified by the converted names. Other files pass untouched, and nothing is written to disk.
"""

import functools
import json
import os

from .models import QKV_LAYOUT_KEY, dit_qkv_layout, read_header
from .native import detect, h3_image, quanto, vae

TAG = "[MiniMax H3]"
DIT_KEY, VAE_KEY = "video_patch_proj.weight", vae.VIDEO_KEYS[0]
# what reForge tells H3's text encoder by (comfy/sd.py detect_te_model)
TE_KEYS = ("visual.deepstack_merger_list.0.norm.weight", "model.layers.49.self_attn.q_proj.weight")
IMAGE_HEADS = f"{detect.WAN2GP_HEADS}weight"
# ComfyUI's names of Sol-H3-VAE's decoder blocks, which Wan2GP's file gives H3's
H3_BLOCKS, SOL_BLOCKS = "decoder.transformer_blocks.", "decoder.blocks."


def is_image_heads(keys) -> bool:
    """MiniMax-H3-Image in Wan2GP's layout; FastH3-Omni has such heads for two streams, which nothing here reads."""
    return IMAGE_HEADS in keys and DIT_KEY in keys and detect.AUDIO_KEY not in keys


def is_text_encoder(keys) -> bool:
    if not quanto.is_quanto(keys):
        return False
    names = {quanto._rename(key) for key in keys}
    return TE_KEYS[0] in names and TE_KEYS[1].replace(".weight", quanto.DATA) in names


def with_grid(metadata, heads: int) -> dict:
    """The metadata with the "config" of Comfy-Org's MiniMax-H3-Image files, which ComfyUI needs."""
    metadata = dict(metadata or {})
    if "config" not in metadata and heads == h3_image.STEPS:
        metadata["config"] = json.dumps({"transformer": {"pdd_steps": heads, "pdd_sigmas": list(h3_image.PDD_SIGMAS)}})
    return metadata


def converted_header(header: dict) -> dict:
    """A safetensors header with the names reForge classifies the file by."""
    if is_image_heads(header):
        heads = header[IMAGE_HEADS]["shape"][0]
        header = {**header, "__metadata__": with_grid(header.get("__metadata__"), heads)}
        detect.official_heads(header)
    elif is_text_encoder(header):
        header = {quanto._rename(key.replace(quanto.DATA, ".weight")): value for key, value in header.items()
                  if not key.endswith((quanto.SCALE, *quanto.UNUSED))}
    return header


def convert(sd: dict, metadata, name: str) -> tuple[dict, dict]:
    """A loaded file in Comfy-Org's layout, with its metadata; any other file as it came."""
    if DIT_KEY in sd:
        if is_image_heads(sd):
            metadata = with_grid(metadata, sd[IMAGE_HEADS].shape[0])
            detect.official_heads(sd)
            print(f"{TAG} {name}: Wan2GP's output heads stacked as MiniMax's")
        if dit_qkv_layout(metadata, sd.keys()) == "interleaved":
            print(f"{TAG} {name}: {detect.grouped_qkv(sd)} attention projections from Wan2GP's head-interleaved rows to the "
                  "grouped ones")
    elif VAE_KEY in sd:
        if vae.qkv_layout(metadata) == "grouped" or vae.is_sol_vae(sd):
            # the conversion also gives the latent statistics, which are H3's
            sd = vae.convert_video_vae(sd, metadata)
            metadata = {key: value for key, value in (metadata or {}).items() if key != QKV_LAYOUT_KEY}
            if vae.is_sol_vae(sd):
                sd = {key.replace(H3_BLOCKS, SOL_BLOCKS): value for key, value in sd.items()}
            print(f"{TAG} {name}: Wan2GP's VAE converted to ComfyUI's names and rows")
        elif h3_image.is_vae(sd):
            sd = h3_image.convert_vae(sd)
    elif is_text_encoder(sd):
        sd = quanto.convert_text_encoder(sd)
        print(f"{TAG} {name}: Wan2GP's quanto int8 text encoder read as int8 with a scale per row")
    return sd, metadata


def _metadata(path) -> dict:
    return read_header(path).get("__metadata__", {}) if str(path).lower().endswith((".safetensors", ".sft")) else {}


def load_torch_file(original):
    """comfy.utils.load_torch_file, which every loader of reForge and ComfyUI reads a file with."""

    @functools.wraps(original)
    def wrapped(ckpt, *args, **kwargs):
        out = original(ckpt, *args, **kwargs)
        pair = isinstance(out, tuple)
        sd = out[0] if pair else out
        if not isinstance(sd, dict) or not (DIT_KEY in sd or VAE_KEY in sd or is_text_encoder(sd)):
            return out
        metadata = (out[1] if pair else None) or _metadata(ckpt)
        sd, metadata = convert(sd, metadata, os.path.basename(str(ckpt)))
        return (sd, metadata) if pair else sd

    return wrapped


def detect_file(original):
    """model_index.detect: what a file is, from its header."""

    @functools.wraps(original)
    def wrapped(path, header, base):
        return original(path, converted_header(header), base)

    return wrapped


def index(original):
    """model_index.index: reForge keeps what it found in a file between runs, so a file it did not know before the
    extension is looked at again (once, its header only)."""
    again = {}

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        from modules_forge import model_index

        entries = original(*args, **kwargs)
        for real, entry in entries.items():
            if entry.get("role") != "unknown" or entry.get("format") != "safetensors":
                continue
            key = real, entry.get("size"), entry.get("mtime")
            if key not in again:
                again[key] = model_index.scan(entry["file"])
            if again[key].get("role") != "unknown":
                entries[real] = {**entry, **again[key]}
        return entries

    return wrapped


def rejection(original):
    """role_loader.rejection: Wan2GP's MiniMax-H3-Image has no "config" in its metadata, which load_torch_file gives it."""

    @functools.wraps(original)
    def wrapped(path):
        reason = original(path)
        if reason is None or not str(path).lower().endswith((".safetensors", ".sft")):
            return reason
        header = read_header(path)
        return None if is_image_heads(header) and header[IMAGE_HEADS]["shape"][0] == h3_image.STEPS else reason

    return wrapped


def list_new(families) -> None:
    """reForge lists its checkpoints before it loads the extensions: once more when one of them is readable only now."""
    from modules import sd_models, shared
    from modules_forge import model_index

    if not getattr(shared.opts, "dit_checkpoints", False):
        return
    listed = {os.path.realpath(info.filename) for info in sd_models.checkpoints_list.values()}
    if any(entry.get("cls") in families and real not in listed for real, entry in model_index.index().items()):
        sd_models.list_models()
